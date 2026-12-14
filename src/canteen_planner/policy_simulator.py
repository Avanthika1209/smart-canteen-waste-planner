"""Decision analytics, safe prep quantity optimizer, and 3-policy cost simulator.

Implements:
- FR-03: Safe prep quantity rules via Newsvendor Critical Ratio under censoring-aware demand.
- FR-04: Waste cost & lost-sales cost simulation across 3 distinct policies.
- FR-05: Per-item uncertainty display + manager override impact recalculation.
- NFR-01: Food-safety & shelf-life constraints (never optimize cost by bypassing stock-life/capacity).
- NFR-02: Explicit declaration of costs, assumptions, and time horizon on all savings estimates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config_loader import PROJECT_ROOT


def compute_unit_economics(
    row: pd.Series | Dict[str, Any],
    shortage_penalty_multiplier: float = 1.0,
    shelf_life_override: Optional[int] = None,
) -> Dict[str, float]:
    """Compute per-unit waste cost, shortage (lost-sales + goodwill) cost, and critical ratio."""
    unit_cost = float(row["unit_cost"])
    selling_price = float(row["selling_price"])
    disposal_cost = float(row["disposal_cost"])
    goodwill_penalty = float(row["goodwill_penalty"]) * float(shortage_penalty_multiplier)
    shelf_life = int(shelf_life_override if shelf_life_override is not None else row["shelf_life_slots"])

    # NFR-01: Single-service perishables (shelf_life_slots == 1) have 0 salvage value;
    # multi-slot items (e.g. shelf_life == 2) only recover a conservative 25% component credit,
    # never violating food-safety holding caps.
    salvage_value = 0.0 if shelf_life <= 1 else round(0.25 * unit_cost, 2)
    waste_cost_per_unit = max(1.0, unit_cost + disposal_cost - salvage_value)

    lost_margin = max(0.0, selling_price - unit_cost)
    shortage_cost_per_unit = max(1.0, lost_margin + goodwill_penalty)

    critical_ratio = shortage_cost_per_unit / (shortage_cost_per_unit + waste_cost_per_unit)
    return {
        "unit_cost": round(unit_cost, 2),
        "selling_price": round(selling_price, 2),
        "disposal_cost": round(disposal_cost, 2),
        "salvage_value": round(salvage_value, 2),
        "waste_cost_per_unit": round(waste_cost_per_unit, 2),
        "shortage_cost_per_unit": round(shortage_cost_per_unit, 2),
        "critical_ratio": round(float(critical_ratio), 4),
        "shelf_life_slots": shelf_life,
    }


def apply_food_safety_constraints(
    raw_qty: float,
    row: pd.Series | Dict[str, Any],
    shelf_life_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Enforce NFR-01 food-safety & stock-life constraints (no automated safety judgments)."""
    max_cap = int(row.get("max_batch_capacity", 250))
    shelf_life = int(shelf_life_override if shelf_life_override is not None else row.get("shelf_life_slots", 1))
    is_closure = bool(row.get("is_closure_excluded", False))

    if is_closure:
        return {
            "safe_qty": 0,
            "capped_by_safety": True,
            "safety_note": "Closure day override active (NFR-03): recommended prep = 0.",
        }

    # For high-perishability single-slot items (especially protein/dairy like Chicken Biryani / Curd Rice),
    # cap safe prep at max_batch_capacity and forbid carryover across services.
    capped = raw_qty > max_cap
    safe_qty = int(np.clip(np.round(raw_qty), 0, max_cap))
    note = (
        f"Shelf-life={shelf_life} slot(s); max safe batch={max_cap}. "
        + ("Capped at safe batch capacity. " if capped else "")
        + "Human manager must perform physical food-safety check (no automated safety judgment)."
    )
    return {
        "safe_qty": safe_qty,
        "capped_by_safety": bool(capped),
        "safety_note": note,
    }


def recommend_prep_quantities(
    forecast_df: pd.DataFrame,
    shortage_penalty_multiplier: float = 1.0,
    shelf_life_overrides: Optional[Dict[str, int]] = None,
    manager_overrides: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """Compute per-item safe prep recommendations across 3 policies + expected costs & manager overrides."""
    shelf_ovr = shelf_life_overrides or {}
    mgr_ovr = manager_overrides or {}

    rows: List[Dict[str, Any]] = []
    for _, row in forecast_df.iterrows():
        item_id = row["item_id"]
        slot = row["meal_slot"]
        ovr_key = f"{item_id}__{slot}"
        s_life_ovr = shelf_ovr.get(item_id)
        econ = compute_unit_economics(row, shortage_penalty_multiplier=shortage_penalty_multiplier, shelf_life_override=s_life_ovr)

        mu = float(row["pred_p50"])
        sigma = max(1.0, float(row.get("pred_std", 8.0)))

        if row.get("is_closure_excluded", False):
            q_naive = 0
            q_low_waste = 0
            q_opt = 0
            safety_info = apply_food_safety_constraints(0, row, s_life_ovr)
        else:
            # Policy 1: Naive baseline (uses baseline observed-sales prediction)
            q_naive = int(max(0, round(float(row.get("baseline_pred", mu)))))
            # Policy 2: Conservative zero-waste (25th percentile)
            q_low_waste_raw = max(0.0, mu + norm.ppf(0.25) * sigma)
            q_low_waste = apply_food_safety_constraints(q_low_waste_raw, row, s_life_ovr)["safe_qty"]
            # Policy 3: Cost-aware Newsvendor on censor-aware forecast
            z_star = float(norm.ppf(np.clip(econ["critical_ratio"], 0.05, 0.95)))
            q_opt_raw = max(0.0, mu + z_star * sigma)
            safety_info = apply_food_safety_constraints(q_opt_raw, row, s_life_ovr)
            q_opt = safety_info["safe_qty"]

        mgr_qty = mgr_ovr.get(ovr_key, mgr_ovr.get(item_id))
        final_qty = int(mgr_qty) if mgr_qty is not None else q_opt
        override_applied = mgr_qty is not None

        # Analytical expected waste and expected shortage under Normal(mu, sigma)
        def expected_costs(q: int) -> Dict[str, float]:
            if row.get("is_closure_excluded", False) and q == 0:
                return {"exp_waste_units": 0.0, "exp_shortage_units": 0.0, "exp_waste_cost": 0.0, "exp_shortage_cost": 0.0, "exp_total_cost": 0.0, "stockout_prob": 0.0}
            z = (q - mu) / sigma
            exp_short = float(sigma * (norm.pdf(z) - z * (1.0 - norm.cdf(z))))
            exp_waste = float(max(0.0, q - mu + exp_short))
            w_cost = exp_waste * econ["waste_cost_per_unit"]
            s_cost = exp_short * econ["shortage_cost_per_unit"]
            return {
                "exp_waste_units": round(exp_waste, 2),
                "exp_shortage_units": round(exp_short, 2),
                "exp_waste_cost": round(w_cost, 2),
                "exp_shortage_cost": round(s_cost, 2),
                "exp_total_cost": round(w_cost + s_cost, 2),
                "stockout_prob": round(float(1.0 - norm.cdf(z)), 4),
            }

        ec_opt = expected_costs(q_opt)
        ec_final = expected_costs(final_qty)

        rows.append(
            {
                "service_date": row.get("service_date_str", row.get("service_date", "")),
                "meal_slot": slot,
                "item_id": item_id,
                "item_name": row.get("item_name", item_id),
                "day_type": row.get("day_type", "weekday"),
                "event_flag": int(row.get("event_flag", 0)),
                "pred_p10": float(row["pred_p10"]),
                "pred_p50": float(row["pred_p50"]),
                "pred_p90": float(row["pred_p90"]),
                "pred_std": round(sigma, 2),
                "critical_ratio": econ["critical_ratio"],
                "waste_cost_per_unit": econ["waste_cost_per_unit"],
                "shortage_cost_per_unit": econ["shortage_cost_per_unit"],
                "shelf_life_slots": econ["shelf_life_slots"],
                "policy_naive_qty": q_naive,
                "policy_low_waste_qty": q_low_waste,
                "policy_newsvendor_qty": q_opt,
                "manager_override_qty": int(mgr_qty) if override_applied else None,
                "final_prep_qty": final_qty,
                "override_applied": override_applied,
                "expected_waste_cost": ec_final["exp_waste_cost"],
                "expected_shortage_cost": ec_final["exp_shortage_cost"],
                "expected_total_cost": ec_final["exp_total_cost"],
                "stockout_probability": ec_final["stockout_prob"],
                "recommended_total_cost": ec_opt["exp_total_cost"],
                "capped_by_safety": safety_info["capped_by_safety"],
                "safety_note": safety_info["safety_note"],
            }
        )

    return pd.DataFrame(rows)


def simulate_three_policies(
    test_forecast_df: pd.DataFrame,
    audit_truth_df: pd.DataFrame | None = None,
    shortage_penalty_multiplier: float = 1.0,
    shelf_life_overrides: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Simulate FR-04 waste cost and lost-sales cost under 3 policies on holdout horizon."""
    rec_df = recommend_prep_quantities(
        test_forecast_df,
        shortage_penalty_multiplier=shortage_penalty_multiplier,
        shelf_life_overrides=shelf_life_overrides,
    )

    merged = test_forecast_df.reset_index(drop=True).copy()
    if audit_truth_df is not None:
        truth_map = audit_truth_df.set_index(["service_date", "meal_slot", "item_id"])["latent_unconstrained_demand"].to_dict()
        actual_demand = [
            float(truth_map.get((r["service_date_str"], r["meal_slot"], r["item_id"]), r["units_sold"]))
            for _, r in merged.iterrows()
        ]
        demand_source = "latent_unconstrained_demand (synthetic audit truth)"
    else:
        actual_demand = merged["units_sold"].to_numpy(dtype=float)
        demand_source = "observed units_sold (right-censored lower bound on stock-out days)"

    rec_df["actual_demand"] = actual_demand
    active_mask = ~merged["is_closure_excluded"].to_numpy(dtype=bool)
    sim_df = rec_df[active_mask].copy()

    policies = [
        ("Policy 1: Naive Rolling Baseline", "policy_naive_qty"),
        ("Policy 2: Conservative Zero-Waste (P25)", "policy_low_waste_qty"),
        ("Policy 3: Censor-Aware Newsvendor (ML)", "policy_newsvendor_qty"),
    ]

    policy_results: List[Dict[str, Any]] = []
    for label, col in policies:
        q = sim_df[col].to_numpy(dtype=float)
        d = sim_df["actual_demand"].to_numpy(dtype=float)
        w_unit = sim_df["waste_cost_per_unit"].to_numpy(dtype=float)
        s_unit = sim_df["shortage_cost_per_unit"].to_numpy(dtype=float)

        sold_sim = np.minimum(q, d)
        waste_units = np.maximum(0.0, q - d)
        shortage_units = np.maximum(0.0, d - q)
        stockouts = (d > q).astype(int)

        waste_cost = float(np.sum(waste_units * w_unit))
        lost_sales_cost = float(np.sum(shortage_units * s_unit))
        total_cost = waste_cost + lost_sales_cost
        fill_rate = float(np.sum(sold_sim) / max(1.0, np.sum(d)))

        policy_results.append(
            {
                "policy_name": label,
                "policy_column": col,
                "total_prepared_units": int(np.sum(q)),
                "total_waste_units": int(round(np.sum(waste_units))),
                "total_shortage_units": int(round(np.sum(shortage_units))),
                "stockout_services": int(np.sum(stockouts)),
                "service_count": int(len(sim_df)),
                "stockout_rate_pct": round(float(np.mean(stockouts) * 100.0), 2),
                "fill_rate_pct": round(fill_rate * 100.0, 2),
                "waste_cost_inr": round(waste_cost, 2),
                "lost_sales_cost_inr": round(lost_sales_cost, 2),
                "total_mismatch_cost_inr": round(total_cost, 2),
            }
        )

    baseline_cost = policy_results[0]["total_mismatch_cost_inr"]
    newsvendor_cost = policy_results[2]["total_mismatch_cost_inr"]
    savings_inr = round(baseline_cost - newsvendor_cost, 2)
    savings_pct = round((savings_inr / baseline_cost * 100.0) if baseline_cost > 0 else 0.0, 2)

    horizon_dates = sorted(sim_df["service_date"].unique().tolist())
    # NFR-02 explicit assumptions & cost declaration
    report = {
        "time_horizon": {
            "start_date": horizon_dates[0] if horizon_dates else "",
            "end_date": horizon_dates[-1] if horizon_dates else "",
            "active_days": len(horizon_dates),
            "active_item_slot_services": int(len(sim_df)),
        },
        "cost_and_assumptions": {
            "currency": "INR",
            "shortage_penalty_multiplier": float(shortage_penalty_multiplier),
            "demand_evaluation_basis": demand_source,
            "waste_cost_formula": "unit_cost + disposal_cost - salvage_value (salvage=0 for shelf_life_slots=1)",
            "shortage_cost_formula": "(selling_price - unit_cost) + goodwill_penalty * shortage_penalty_multiplier",
            "food_safety_constraint_nfr01": "Single-service items strictly discarded after service; prep capped at max_batch_capacity.",
        },
        "policies": policy_results,
        "net_savings_vs_naive_baseline_inr": savings_inr,
        "net_savings_vs_naive_baseline_pct": savings_pct,
        "per_item_recommendations": sim_df.to_dict(orient="records"),
    }
    return report


def save_policy_simulation_outputs(sim_report: Dict[str, Any]) -> None:
    """Persist FR-04 policy comparison summary and per-item results to reports/."""
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with (reports_dir / "policy_simulation_summary.json").open("w", encoding="utf-8") as f:
        # Store compact summary + horizon without huge inline row duplication
        compact = {k: v for k, v in sim_report.items() if k != "per_item_recommendations"}
        json.dump(compact, f, indent=2)
    pd.DataFrame(sim_report["policies"]).to_csv(reports_dir / "policy_comparison_table.csv", index=False)
    pd.DataFrame(sim_report["per_item_recommendations"]).to_csv(reports_dir / "holdout_policy_item_details.csv", index=False)
