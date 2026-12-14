"""Command-line interface for Smart Canteen Food Waste Planner (ML-05)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from typing import Dict

import numpy as np
import pandas as pd

from .config_loader import (
    PROJECT_ROOT,
    load_closure_overrides,
    load_team_variant,
    save_closure_overrides,
)
from .data_generator import ITEM_SLOTS
from .data_pipeline import clean_and_reconcile
from .modeling import MODEL_VERSION, compute_lag_features, load_saved_bundle
from .pipeline_runner import run_full_pipeline
from .policy_simulator import recommend_prep_quantities, simulate_three_policies


def _parse_kv_int(items: list[str] | None) -> Dict[str, int]:
    out: Dict[str, int] = {}
    if not items:
        return out
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Expected KEY=VALUE format, got '{raw}'")
        k, v = raw.split("=", 1)
        val = int(v)
        if val < 0:
            raise ValueError(f"Quantity/value must be non-negative, got '{raw}'")
        out[k.strip()] = val
    return out


def build_next_service_frame(
    service_date: str,
    meal_slot: str,
    day_type: str,
    event_flag: int,
    exam_flag: int,
    rain_flag: int,
    temp_c: float,
    is_closure: bool = False,
) -> pd.DataFrame:
    """Construct valid next-service feature frame from latest historical lags."""
    valid_slots = {"breakfast", "lunch", "dinner"}
    slot = meal_slot.strip().lower()
    if slot not in valid_slots:
        raise ValueError(f"Invalid meal_slot '{meal_slot}'. Must be one of {sorted(valid_slots)}.")

    valid_days = {"weekday", "weekend", "exam", "closure"}
    dtype = day_type.strip().lower()
    if dtype not in valid_days:
        raise ValueError(f"Invalid day_type '{day_type}'. Must be one of {sorted(valid_days)}.")

    dt = pd.to_datetime(service_date, format="%Y-%m-%d", errors="raise")
    variant = load_team_variant()
    cleaned_df, _ = clean_and_reconcile(save_outputs=False)
    featured = compute_lag_features(cleaned_df)
    active_hist = featured[~featured["is_closure_excluded"]].sort_values("service_date_dt")

    rows = []
    for item in variant["items"]:
        item_id = item["item_id"]
        if slot not in ITEM_SLOTS.get(item_id, ["lunch", "dinner"]):
            continue
        hist_item = active_hist[(active_hist["item_id"] == item_id) & (active_hist["meal_slot"] == slot)]
        if len(hist_item):
            last_row = hist_item.iloc[-1]
            lag_1 = float(last_row["units_sold"] * (1.15 if last_row["is_censored"] else 1.0))
            roll_7 = float(hist_item["units_sold"].tail(7).mean())
            censor_7 = float(hist_item["is_censored"].tail(7).mean())
        else:
            lag_1 = 60.0
            roll_7 = 60.0
            censor_7 = 0.0

        dow = int(dt.weekday())
        rows.append(
            {
                "service_date_dt": dt,
                "service_date_str": dt.strftime("%Y-%m-%d"),
                "meal_slot": slot,
                "item_id": item_id,
                "item_name": item["item_name"],
                "price_band": item["price_band"],
                "day_type": "closure" if is_closure else dtype,
                "event_flag": int(event_flag),
                "exam_flag": int(exam_flag),
                "rain_flag": int(rain_flag),
                "temp_c": float(temp_c),
                "dow_sin": float(np.sin(2 * np.pi * dow / 7.0)),
                "dow_cos": float(np.cos(2 * np.pi * dow / 7.0)),
                "lag_1_sales": lag_1,
                "rolling_7d_mean": roll_7,
                "rolling_7d_censor_rate": censor_7,
                "unit_cost": float(item["unit_cost"]),
                "selling_price": float(item["selling_price"]),
                "disposal_cost": float(item["disposal_cost"]),
                "goodwill_penalty": float(item["goodwill_penalty"]),
                "shelf_life_slots": int(item["shelf_life_slots"]),
                "max_batch_capacity": int(item["max_batch_capacity"]),
                "is_closure_excluded": bool(is_closure or dtype == "closure"),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smart Canteen Food Waste Planner CLI (ML-05)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Run data pipeline, model training, and 3-policy simulation")
    p_train.add_argument("--regenerate-raw", action="store_true", help="Regenerate synthetic raw data")

    p_fc = sub.add_parser("forecast", help="Forecast next-service demand and safe prep quantities")
    p_fc.add_argument("--date", default="2026-10-13", help="Service date YYYY-MM-DD")
    p_fc.add_argument("--slot", default="lunch", choices=["breakfast", "lunch", "dinner"])
    p_fc.add_argument("--day-type", default="weekday", choices=["weekday", "weekend", "exam", "closure"])
    p_fc.add_argument("--event-flag", type=int, default=0, choices=[0, 1])
    p_fc.add_argument("--exam-flag", type=int, default=0, choices=[0, 1])
    p_fc.add_argument("--rain-flag", type=int, default=0, choices=[0, 1])
    p_fc.add_argument("--temp-c", type=float, default=27.0)
    p_fc.add_argument("--shortage-mult", type=float, default=1.0, help="Shortage goodwill multiplier")
    p_fc.add_argument("--override", nargs="*", help="Manager override ITEM-04=140")
    p_fc.add_argument("--shelf-life", nargs="*", help="Perishability override ITEM-04=2")
    p_fc.add_argument("--closure", action="store_true", help="Mark as unusual closure day (NFR-03)")

    p_sim = sub.add_parser("simulate", help="Simulate 3 policies on holdout horizon")
    p_sim.add_argument("--shortage-mult", type=float, default=1.0)
    p_sim.add_argument("--shelf-life", nargs="*", help="Perishability override ITEM-04=2")

    p_cls = sub.add_parser("closure", help="Register manual unusual closure day override (NFR-03)")
    p_cls.add_argument("--date", required=True, help="Closure date YYYY-MM-DD")
    p_cls.add_argument("--slot", default="ALL", help="Meal slot or ALL")
    p_cls.add_argument("--reason", default="Manual canteen closure correction")

    args = parser.parse_args(argv)

    try:
        if args.command == "train":
            res = run_full_pipeline(regenerate_raw=args.regenerate_raw)
            print(json.dumps(res, indent=2))
            return 0

        if args.command == "forecast":
            if args.shortage_mult < 0:
                raise ValueError("--shortage-mult must be >= 0")
            bundle = load_saved_bundle(MODEL_VERSION)
            frame = build_next_service_frame(
                service_date=args.date,
                meal_slot=args.slot,
                day_type=args.day_type,
                event_flag=args.event_flag,
                exam_flag=args.exam_flag,
                rain_flag=args.rain_flag,
                temp_c=args.temp_c,
                is_closure=args.closure,
            )
            fc = bundle.predict_with_uncertainty(frame)
            fc["baseline_pred"] = np.round(bundle.baseline.predict(frame), 2)
            mgr_ovr = _parse_kv_int(args.override)
            shelf_ovr = _parse_kv_int(args.shelf_life)
            rec = recommend_prep_quantities(
                fc,
                shortage_penalty_multiplier=args.shortage_mult,
                shelf_life_overrides=shelf_ovr,
                manager_overrides=mgr_ovr,
            )
            print(rec.to_json(orient="records", indent=2))
            return 0

        if args.command == "simulate":
            if args.shortage_mult < 0:
                raise ValueError("--shortage-mult must be >= 0")
            cleaned_df, _ = clean_and_reconcile(save_outputs=False)
            featured = compute_lag_features(cleaned_df)
            test_df = featured[featured["split"] == "test"].copy()
            bundle = load_saved_bundle(MODEL_VERSION)
            fc = bundle.predict_with_uncertainty(test_df)
            fc["baseline_pred"] = np.round(bundle.baseline.predict(test_df), 2)
            audit_path = PROJECT_ROOT / "data" / "raw" / "synthetic_ground_truth_audit.csv"
            audit_df = pd.read_csv(audit_path) if audit_path.exists() else None
            shelf_ovr = _parse_kv_int(args.shelf_life)
            sim = simulate_three_policies(
                fc,
                audit_truth_df=audit_df,
                shortage_penalty_multiplier=args.shortage_mult,
                shelf_life_overrides=shelf_ovr,
            )
            compact = {k: v for k, v in sim.items() if k != "per_item_recommendations"}
            print(json.dumps(compact, indent=2))
            return 0

        if args.command == "closure":
            datetime.strptime(args.date, "%Y-%m-%d")
            ovr = load_closure_overrides()
            ovr.setdefault("closure_days", []).append(
                {
                    "service_date": args.date,
                    "meal_slot": args.slot,
                    "reason": args.reason,
                    "exclude_from_training": True,
                    "approved_by": "CLI Manager",
                }
            )
            path = save_closure_overrides(ovr)
            print(json.dumps({"status": "saved", "path": str(path), "closure_days": ovr["closure_days"]}, indent=2))
            return 0

    except Exception as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
