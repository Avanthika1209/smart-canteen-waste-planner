"""Comprehensive unit, integration, and acceptance tests (FR-01..05, NFR-01..03, AT-01..03)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from canteen_planner.app import create_app
from canteen_planner.cli import build_next_service_frame, main as cli_main
from canteen_planner.config_loader import PROJECT_ROOT, load_team_variant
from canteen_planner.data_pipeline import clean_and_reconcile, reconcile_inventory
from canteen_planner.modeling import (
    CensorAwareRidgeDemandModel,
    MODEL_VERSION,
    compute_lag_features,
    load_saved_bundle,
)
from canteen_planner.pipeline_runner import run_full_pipeline
from canteen_planner.policy_simulator import (
    apply_food_safety_constraints,
    recommend_prep_quantities,
    simulate_three_policies,
)


@pytest.fixture(scope="module")
def pipeline_outputs():
    """Ensure pipeline artifacts exist and return cleaned dataframe + bundle."""
    run_full_pipeline(regenerate_raw=False)
    cleaned_df, summary = clean_and_reconcile(save_outputs=False)
    bundle = load_saved_bundle(MODEL_VERSION)
    return cleaned_df, summary, bundle


def test_fr01_inventory_reconciliation():
    """FR-01: prepared = sold + leftover unless documented other disposal exists."""
    sample = pd.DataFrame(
        [
            {"units_prepared": 100, "units_sold": 90, "leftover_units": 10, "other_disposal_units": 0, "disposal_reason": ""},
            {"units_prepared": 100, "units_sold": 85, "leftover_units": 11, "other_disposal_units": 4, "disposal_reason": "Dropped tray"},
            {"units_prepared": 100, "units_sold": 85, "leftover_units": 10, "other_disposal_units": 0, "disposal_reason": ""},
        ]
    )
    res = reconcile_inventory(sample)
    assert list(res["reconciliation_status"]) == [
        "PASS",
        "PASS_WITH_DOCUMENTED_DISPOSAL",
        "DISCREPANCY",
    ]
    assert list(res["reconciliation_diff"]) == [0, 0, 5]


def test_fr02_chronological_split_and_models(pipeline_outputs):
    """FR-02 & T4: Verify strict chronological split and baseline vs ML models."""
    cleaned_df, summary, bundle = pipeline_outputs
    train_max = cleaned_df[cleaned_df["split"] == "train"]["service_date_dt"].max()
    val_min = cleaned_df[cleaned_df["split"] == "val"]["service_date_dt"].min()
    val_max = cleaned_df[cleaned_df["split"] == "val"]["service_date_dt"].max()
    test_min = cleaned_df[cleaned_df["split"] == "test"]["service_date_dt"].min()

    assert train_max < val_min
    assert val_max < test_min
    assert summary["reconciliation_summary"]["DISCREPANCY"] == 2
    assert summary["reconciliation_summary"]["PASS_WITH_DOCUMENTED_DISPOSAL"] == 2
    assert bundle.selected_model_name in {"censor_aware_ridge", "poisson_glm"}


def test_at01_best_seller_sells_out_early_censoring(pipeline_outputs):
    """AT-01: A best-selling item sells out early -> model cannot assume observed sales == unconstrained demand."""
    cleaned_df, _, bundle = pipeline_outputs
    featured = compute_lag_features(cleaned_df)
    train_df = featured[featured["split"] == "train"].copy()

    # Check EM uncensored training targets for censored rows of best-seller ITEM-04 (Chicken Biryani)
    censored_biryani = train_df[
        (train_df["item_id"] == "ITEM-04") & (train_df["is_censored"]) & (~train_df["is_closure_excluded"])
    ].reset_index(drop=True)
    assert len(censored_biryani) >= 5

    active_train = train_df[~train_df["is_closure_excluded"]].reset_index(drop=True)
    em_targets = bundle.ridge_model.uncensored_train_targets_
    assert em_targets is not None

    cens_mask = (active_train["item_id"] == "ITEM-04") & (active_train["is_censored"])
    obs_sold = active_train.loc[cens_mask, "units_sold"].to_numpy(dtype=float)
    reconstructed = em_targets[cens_mask.to_numpy()]

    # Unconstrained demand reconstruction must strictly exceed censored observed sales
    assert np.all(reconstructed > obs_sold)
    assert float(np.mean(reconstructed - obs_sold)) > 3.0


def test_at02_planned_event_cancelled_changes_prep(pipeline_outputs):
    """AT-02: One planned event is cancelled -> new prep advice responds to changed event feature."""
    _, _, bundle = pipeline_outputs
    with_event = build_next_service_frame("2026-10-13", "lunch", "weekday", event_flag=1, exam_flag=0, rain_flag=0, temp_c=27.0)
    cancelled_event = build_next_service_frame("2026-10-13", "lunch", "weekday", event_flag=0, exam_flag=0, rain_flag=0, temp_c=27.0)

    fc_with = bundle.predict_with_uncertainty(with_event)
    fc_without = bundle.predict_with_uncertainty(cancelled_event)
    fc_with["baseline_pred"] = bundle.baseline.predict(with_event)
    fc_without["baseline_pred"] = bundle.baseline.predict(cancelled_event)

    rec_with = recommend_prep_quantities(fc_with)
    rec_without = recommend_prep_quantities(fc_without)

    assert int(rec_without["policy_newsvendor_qty"].sum()) < int(rec_with["policy_newsvendor_qty"].sum())
    assert float(fc_without["pred_p50"].sum()) < float(fc_with["pred_p50"].sum())


def test_at03_shortage_penalty_tradeoff(pipeline_outputs):
    """AT-03: Mentor changes shortage penalty -> impacts prep quantity and expected cost trade-off."""
    _, _, bundle = pipeline_outputs
    frame = build_next_service_frame("2026-10-13", "lunch", "weekday", event_flag=0, exam_flag=0, rain_flag=0, temp_c=27.0)
    fc = bundle.predict_with_uncertainty(frame)
    fc["baseline_pred"] = bundle.baseline.predict(frame)

    low_pen = recommend_prep_quantities(fc, shortage_penalty_multiplier=0.3)
    high_pen = recommend_prep_quantities(fc, shortage_penalty_multiplier=2.5)

    assert int(high_pen["policy_newsvendor_qty"].sum()) > int(low_pen["policy_newsvendor_qty"].sum())
    assert float(high_pen["expected_waste_cost"].sum()) > float(low_pen["expected_waste_cost"].sum())
    assert float(high_pen["critical_ratio"].mean()) > float(low_pen["critical_ratio"].mean())


def test_fr04_fr05_nfr01_nfr03_constraints(pipeline_outputs):
    """FR-04, FR-05, NFR-01, NFR-03: 3-policy simulation, uncertainty + overrides, safety caps & closures."""
    cleaned_df, _, bundle = pipeline_outputs
    featured = compute_lag_features(cleaned_df)
    test_df = featured[featured["split"] == "test"].copy()
    fc = bundle.predict_with_uncertainty(test_df)
    fc["baseline_pred"] = bundle.baseline.predict(test_df)
    audit_df = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "synthetic_ground_truth_audit.csv")

    sim = simulate_three_policies(fc, audit_truth_df=audit_df)
    assert len(sim["policies"]) == 3
    assert sim["net_savings_vs_naive_baseline_inr"] > 0

    # NFR-01 batch capacity safety cap
    capped = apply_food_safety_constraints(9999, {"max_batch_capacity": 190, "shelf_life_slots": 1})
    assert capped["safe_qty"] == 190
    assert capped["capped_by_safety"] is True

    # FR-05 uncertainty & manager override
    next_fc = bundle.predict_with_uncertainty(
        build_next_service_frame("2026-10-13", "lunch", "weekday", 0, 0, 0, 27.0)
    )
    assert (next_fc["pred_p10"] <= next_fc["pred_p50"]).all()
    assert (next_fc["pred_p50"] <= next_fc["pred_p90"]).all()
    ovr = recommend_prep_quantities(next_fc, manager_overrides={"ITEM-04__lunch": 155})
    row_biryani = ovr[ovr["item_id"] == "ITEM-04"].iloc[0]
    assert row_biryani["final_prep_qty"] == 155
    assert bool(row_biryani["override_applied"]) is True

    # NFR-03 closure day forces 0 prep
    closed_fc = bundle.predict_with_uncertainty(
        build_next_service_frame("2026-10-14", "lunch", "closure", 0, 0, 0, 27.0, is_closure=True)
    )
    closed_rec = recommend_prep_quantities(closed_fc)
    assert int(closed_rec["final_prep_qty"].sum()) == 0


def test_flask_dashboard_endpoints_and_error_handling(pipeline_outputs):
    """T6: Verify login-first auth flow, dashboard UI, API endpoints, and graceful error handling."""
    app = create_app()
    client = app.test_client()

    # Unauthenticated access to / redirects to /login, and API returns 401
    r_unauth_home = client.get("/")
    assert r_unauth_home.status_code == 302
    assert "/login" in r_unauth_home.headers["Location"]
    assert client.get("/api/overview").status_code == 401

    r_login_page = client.get("/login")
    assert r_login_page.status_code == 200
    assert b"Sign In to Planner" in r_login_page.data

    # Invalid credentials rejected
    r_bad_login = client.post("/login", data={"username": "manager", "password": "wrong"})
    assert r_bad_login.status_code == 401
    assert b"Invalid username or password" in r_bad_login.data

    # Valid login lands on dashboard
    r_login = client.post(
        "/login",
        data={"username": "manager", "password": "canteen-mgr"},
        follow_redirects=True,
    )
    assert r_login.status_code == 200
    assert b"Smart Canteen Food Waste Planner" in r_login.data
    assert b"Canteen Kitchen Manager" in r_login.data

    r_over = client.get("/api/overview")
    assert r_over.status_code == 200
    assert "model_metadata" in r_over.get_json()

    r_fc = client.post(
        "/api/forecast",
        json={"service_date": "2026-10-13", "meal_slot": "lunch", "day_type": "weekday", "shortage_penalty_multiplier": 1.2},
    )
    assert r_fc.status_code == 200
    assert len(r_fc.get_json()["items"]) == 6

    r_bad = client.post("/api/forecast", json={"meal_slot": "midnight_snack"})
    assert r_bad.status_code == 400
    assert "error" in r_bad.get_json()

    r_led = client.get("/api/ledger?status=DISCREPANCY")
    assert r_led.status_code == 200
    assert r_led.get_json()["total_matching"] == 2

    # Logout clears session
    r_out = client.get("/logout")
    assert r_out.status_code == 302
    assert client.get("/api/overview").status_code == 401
