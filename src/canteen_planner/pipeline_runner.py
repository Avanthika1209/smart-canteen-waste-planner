"""End-to-end orchestrator for data generation, cleaning, modeling, and policy simulation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

from .config_loader import PROJECT_ROOT, load_team_variant
from .data_generator import generate_raw_datasets
from .data_pipeline import clean_and_reconcile
from .modeling import train_and_evaluate
from .policy_simulator import save_policy_simulation_outputs, simulate_three_policies


def run_full_pipeline(regenerate_raw: bool = False) -> Dict[str, Any]:
    """Run data pipeline, model training, uncertainty calibration, and 3-policy simulation."""
    raw_log = PROJECT_ROOT / "data" / "raw" / "canteen_daily_log_raw.csv"
    audit_path = PROJECT_ROOT / "data" / "raw" / "synthetic_ground_truth_audit.csv"
    if regenerate_raw or not raw_log.exists():
        generate_raw_datasets()

    cleaned_df, cleaning_summary = clean_and_reconcile(save_outputs=True)
    audit_df = pd.read_csv(audit_path) if audit_path.exists() else None

    bundle, test_with_ci = train_and_evaluate(
        cleaned_df,
        audit_truth_df=audit_df,
        save_model=True,
    )

    variant = load_team_variant()
    sim_report = simulate_three_policies(
        test_with_ci,
        audit_truth_df=audit_df,
        shortage_penalty_multiplier=float(variant.get("default_shortage_goodwill_multiplier", 1.0)),
    )
    save_policy_simulation_outputs(sim_report)

    return {
        "cleaning_summary": cleaning_summary,
        "metrics_summary": bundle.metrics_summary,
        "policy_simulation": {k: v for k, v in sim_report.items() if k != "per_item_recommendations"},
    }


if __name__ == "__main__":
    import json

    result = run_full_pipeline(regenerate_raw=True)
    print(json.dumps(result, indent=2))
