"""Data cleaning, FR-01 reconciliation, NFR-03 closure override, and EDA pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config_loader import (
    PROJECT_ROOT,
    get_item_lookup,
    load_closure_overrides,
    load_team_variant,
)

REQUIRED_MIN_FIELDS = [
    "service_date",
    "meal_slot",
    "item_id",
    "units_prepared",
    "units_sold",
    "leftover_units",
    "price_band",
    "event_flag",
    "day_type",
]


def reconcile_inventory(df: pd.DataFrame) -> pd.DataFrame:
    """Apply FR-01 check: prepared = sold + leftover when no other disposal is documented."""
    out = df.copy()
    if "other_disposal_units" not in out.columns:
        out["other_disposal_units"] = 0
    if "disposal_reason" not in out.columns:
        out["disposal_reason"] = ""

    out["other_disposal_units"] = pd.to_numeric(out["other_disposal_units"], errors="coerce").fillna(0).astype(int)
    out["disposal_reason"] = out["disposal_reason"].fillna("").astype(str).str.strip()

    expected_no_disposal = out["units_sold"] + out["leftover_units"]
    expected_with_disposal = expected_no_disposal + out["other_disposal_units"]
    out["reconciliation_diff"] = out["units_prepared"] - expected_with_disposal

    statuses: List[str] = []
    for _, row in out.iterrows():
        has_doc_disposal = row["other_disposal_units"] > 0 and bool(row["disposal_reason"])
        if row["other_disposal_units"] == 0 and row["units_prepared"] == (row["units_sold"] + row["leftover_units"]):
            statuses.append("PASS")
        elif has_doc_disposal and row["reconciliation_diff"] == 0:
            statuses.append("PASS_WITH_DOCUMENTED_DISPOSAL")
        else:
            statuses.append("DISCREPANCY")
    out["reconciliation_status"] = statuses
    return out


def apply_closure_overrides(
    df: pd.DataFrame,
    overrides_cfg: Dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Apply NFR-03 manual closure day corrections."""
    out = df.copy()
    cfg = overrides_cfg if overrides_cfg is not None else load_closure_overrides()
    closure_entries = cfg.get("closure_days", [])

    if "closure_flag" not in out.columns:
        out["closure_flag"] = 0
    out["closure_flag"] = pd.to_numeric(out["closure_flag"], errors="coerce").fillna(0).astype(int)
    out["is_closure_excluded"] = out["closure_flag"] == 1
    out["closure_override_reason"] = ""

    for entry in closure_entries:
        target_date = str(entry.get("service_date", "")).strip()
        target_slot = str(entry.get("meal_slot", "ALL")).strip().lower()
        exclude = bool(entry.get("exclude_from_training", True))
        reason = str(entry.get("reason", "Manual closure correction"))
        mask = out["service_date_str"] == target_date
        if target_slot != "all":
            mask = mask & (out["meal_slot"] == target_slot)
        out.loc[mask, "is_closure_excluded"] = exclude
        out.loc[mask, "closure_override_reason"] = reason
        if exclude:
            out.loc[mask, "day_type"] = "closure"

    return out


def clean_and_reconcile(
    raw_log_path: Path | str | None = None,
    variant_cfg: Dict[str, Any] | None = None,
    overrides_cfg: Dict[str, Any] | None = None,
    save_outputs: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run T2 cleaning, FR-01 reconciliation, FR-03 censoring flags, and chronological splits."""
    raw_path = Path(raw_log_path) if raw_log_path else PROJECT_ROOT / "data" / "raw" / "canteen_daily_log_raw.csv"
    variant = variant_cfg if variant_cfg is not None else load_team_variant()
    item_lookup = get_item_lookup(variant)

    raw_df = pd.read_csv(raw_path)
    missing_cols = [c for c in REQUIRED_MIN_FIELDS if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required schema columns: {missing_cols}")

    cleaning_events: List[Dict[str, Any]] = []
    missingness_before = raw_df.isna().sum().to_dict()
    empty_str_weather = int((raw_df.get("weather", pd.Series(dtype=str)).fillna("") == "").sum())
    if "weather" in missingness_before:
        missingness_before["weather"] = int(missingness_before["weather"]) + empty_str_weather

    df = raw_df.copy()

    # Standardize string columns
    orig_slots = df["meal_slot"].astype(str)
    df["meal_slot"] = orig_slots.str.strip().str.lower()
    slot_fixed = int((orig_slots != df["meal_slot"]).sum())
    if slot_fixed:
        cleaning_events.append({"field": "meal_slot", "action": "strip_and_lowercase", "rows_affected": slot_fixed})

    orig_pb = df["price_band"].astype(str)
    df["price_band"] = orig_pb.str.strip().str.lower()
    pb_fixed = int((orig_pb != df["price_band"]).sum())
    if pb_fixed:
        cleaning_events.append({"field": "price_band", "action": "strip_and_lowercase", "rows_affected": pb_fixed})

    df["day_type"] = df["day_type"].astype(str).str.strip().str.lower()
    df["item_id"] = df["item_id"].astype(str).str.strip()

    # Parse dates and enforce strict chronological ordering
    df["service_date_dt"] = pd.to_datetime(df["service_date"], errors="raise")
    df["service_date_str"] = df["service_date_dt"].dt.strftime("%Y-%m-%d")

    # Impute missing weather/temp_c with same-day mode/median (non-target covariates)
    if "temp_c" in df.columns:
        missing_temp = int(df["temp_c"].isna().sum())
        if missing_temp:
            day_median = df.groupby("service_date_str")["temp_c"].transform("median")
            df["temp_c"] = df["temp_c"].fillna(day_median).fillna(df["temp_c"].median())
            cleaning_events.append({"field": "temp_c", "action": "same_day_median_imputation", "rows_affected": missing_temp})
    else:
        df["temp_c"] = 26.0

    if "weather" in df.columns:
        df["weather"] = df["weather"].replace("", np.nan)
        missing_w = int(df["weather"].isna().sum())
        if missing_w:
            day_mode = df.groupby("service_date_str")["weather"].transform(
                lambda s: s.mode().iloc[0] if not s.mode().empty else "pleasant"
            )
            df["weather"] = df["weather"].fillna(day_mode).fillna("pleasant")
            cleaning_events.append({"field": "weather", "action": "same_day_mode_imputation", "rows_affected": missing_w})
    else:
        df["weather"] = "pleasant"

    if "rain_flag" not in df.columns:
        df["rain_flag"] = df["weather"].isin(["rainy", "heavy_rain"]).astype(int)
    if "exam_flag" not in df.columns:
        df["exam_flag"] = (df["day_type"] == "exam").astype(int)

    for col in ["units_prepared", "units_sold", "leftover_units", "event_flag", "exam_flag", "rain_flag"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)

    # Sort chronologically and by item/slot
    df = df.sort_values(["service_date_dt", "meal_slot", "item_id"]).reset_index(drop=True)

    # Apply NFR-03 closure overrides
    df = apply_closure_overrides(df, overrides_cfg=overrides_cfg)

    # Apply FR-01 inventory reconciliation
    df = reconcile_inventory(df)

    # Attach cost & perishability metadata from team variant
    df["item_name"] = df["item_id"].map(lambda x: item_lookup.get(x, {}).get("item_name", x))
    df["unit_cost"] = df["item_id"].map(lambda x: float(item_lookup.get(x, {}).get("unit_cost", 30.0)))
    df["selling_price"] = df["item_id"].map(lambda x: float(item_lookup.get(x, {}).get("selling_price", 60.0)))
    df["disposal_cost"] = df["item_id"].map(lambda x: float(item_lookup.get(x, {}).get("disposal_cost", 2.0)))
    df["goodwill_penalty"] = df["item_id"].map(lambda x: float(item_lookup.get(x, {}).get("goodwill_penalty", 15.0)))
    df["shelf_life_slots"] = df["item_id"].map(lambda x: int(item_lookup.get(x, {}).get("shelf_life_slots", 1)))
    df["max_batch_capacity"] = df["item_id"].map(lambda x: int(item_lookup.get(x, {}).get("max_batch_capacity", 250)))
    df["perishability_tier"] = df["item_id"].map(lambda x: str(item_lookup.get(x, {}).get("perishability_tier", "high")))

    # FR-03 Stock-out censoring indicator
    df["is_censored"] = (
        (df["leftover_units"] == 0)
        & (df["units_sold"] >= df["units_prepared"])
        & (~df["is_closure_excluded"])
    )
    df["censoring_note"] = np.where(
        df["is_censored"],
        "Right-censored: units_sold reached units_prepared with 0 leftover; true demand >= units_sold",
        np.where(df["is_closure_excluded"], "Closure override applied (NFR-03)", "Uncensored observation"),
    )

    # Chronological train/val/test split
    unique_dates = sorted(df["service_date_str"].unique())
    split_cfg = variant.get("split_config", {"train_days": 28, "val_days": 7, "test_days": 7})
    n_train = int(split_cfg.get("train_days", 28))
    n_val = int(split_cfg.get("val_days", 7))

    date_to_split: Dict[str, str] = {}
    for idx, d in enumerate(unique_dates):
        if idx < n_train:
            date_to_split[d] = "train"
        elif idx < n_train + n_val:
            date_to_split[d] = "val"
        else:
            date_to_split[d] = "test"
    df["split"] = df["service_date_str"].map(date_to_split)

    # Calendar / time features
    df["day_of_week_num"] = df["service_date_dt"].dt.weekday
    df["day_of_week_name"] = df["service_date_dt"].dt.day_name()
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week_num"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week_num"] / 7.0)
    df["service_day_index"] = (df["service_date_dt"] - df["service_date_dt"].min()).dt.days

    # Summary & audit metadata
    reconcil_counts = df["reconciliation_status"].value_counts().to_dict()
    censored_by_item = (
        df[~df["is_closure_excluded"]]
        .groupby("item_id")["is_censored"]
        .agg(["sum", "count", "mean"])
        .reset_index()
        .rename(columns={"sum": "censored_services", "count": "total_services", "mean": "censoring_rate"})
    )

    summary = {
        "total_rows": int(len(df)),
        "unique_dates": int(len(unique_dates)),
        "date_range": [unique_dates[0], unique_dates[-1]] if unique_dates else [],
        "missingness_before": {k: int(v) for k, v in missingness_before.items()},
        "cleaning_events": cleaning_events,
        "reconciliation_summary": {k: int(v) for k, v in reconcil_counts.items()},
        "discrepancy_rows": df[df["reconciliation_status"] == "DISCREPANCY"][
            ["service_date_str", "meal_slot", "item_id", "units_prepared", "units_sold", "leftover_units", "other_disposal_units", "reconciliation_diff", "notes"]
        ].to_dict(orient="records"),
        "closure_excluded_rows": int(df["is_closure_excluded"].sum()),
        "total_censored_rows": int(df["is_censored"].sum()),
        "censoring_rate_overall": round(float(df[~df["is_closure_excluded"]]["is_censored"].mean()), 4),
        "censoring_by_item": censored_by_item.to_dict(orient="records"),
        "split_counts": {k: int(v) for k, v in df["split"].value_counts().to_dict().items()},
    }

    if save_outputs:
        cleaned_dir = PROJECT_ROOT / "data" / "cleaned"
        reports_dir = PROJECT_ROOT / "reports"
        cleaned_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        df.to_csv(cleaned_dir / "canteen_daily_log_cleaned.csv", index=False)
        ledger_cols = [
            "service_date_str",
            "meal_slot",
            "item_id",
            "item_name",
            "units_prepared",
            "units_sold",
            "leftover_units",
            "other_disposal_units",
            "disposal_reason",
            "reconciliation_diff",
            "reconciliation_status",
            "is_censored",
            "is_closure_excluded",
            "censoring_note",
            "split",
        ]
        df[ledger_cols].to_csv(reports_dir / "reconciled_item_ledger.csv", index=False)
        with (reports_dir / "cleaning_and_reconciliation_log.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return df, summary
