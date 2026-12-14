# T1 | Use-Case Definition & Requirement Traceability Matrix (ML-05)

## 1. One-Page Use-Case Definition
- **Project**: ML-05 — Smart Canteen Food Waste Planner
- **Decision Question**: *How much of each menu item should a campus canteen prepare per meal slot to reduce food waste without causing frequent stock-outs?*
- **Target & Output Definition**:
  - **Target**: Next-service unconstrained item demand ($D_{i,s,t}$ in integer meal units) per `(item_id, meal_slot)` on `service_date`.
  - **Outputs**: Point forecast (`pred_p50`), 80% prediction interval (`[pred_p10, pred_p90]`), Critical-Ratio safe prep quantity (`policy_newsvendor_qty`), expected waste/shortage costs (₹), and manager-override final prep quantity (`final_prep_qty`).
- **Primary Decision User**: Canteen Kitchen Manager (sets daily prep sheet before each meal slot and applies manual overrides/closures); secondary users: Storekeeper (reconciliation audit) and Campus Operations Mentor.
- **Explicit Exclusions**:
  - **No automated food-safety judgments** (human kitchen manager performs temperature, spoilage, and hygiene checks).
  - No automated supplier procurement/ERP ordering or student-level PII tracking.

## 2. Requirement-to-Test Traceability Table

| Req ID | Requirement Summary | Implementation Module / Symbol | Verification Test / Evidence |
| :--- | :--- | :--- | :--- |
| **FR-01** | Check `prepared = sold + leftover` when no other disposal is documented | `data_pipeline.reconcile_inventory` | `test_fr01_inventory_reconciliation`, `reports/reconciled_item_ledger.csv` |
| **FR-02** | Build seasonal/rolling baseline and candidate ML demand models | `modeling.SeasonalRollingBaseline`, `CensorAwareRidgeDemandModel`, `CensorAwarePoissonGLM` | `test_fr02_chronological_split_and_models`, `reports/results_summary_table.csv` |
| **FR-03** | Estimate safe quantity rules and document stock-out censoring | `modeling.CensorAwareRidgeDemandModel` (EM uncensoring), `policy_simulator.recommend_prep_quantities` | `test_at01_best_seller_sells_out_early_censoring`, `reports/acceptance_test_evidence.json` |
| **FR-04** | Simulate waste cost and lost-sales cost under three policies | `policy_simulator.simulate_three_policies` | `test_fr04_fr05_nfr01_nfr03_constraints`, `reports/policy_comparison_table.csv` |
| **FR-05** | Present per-item uncertainty and manager override feature | `TrainedForecasterBundle.predict_with_uncertainty`, `app.py:/api/forecast`, `cli.py:forecast --override` | `test_fr04_fr05_nfr01_nfr03_constraints`, `test_flask_dashboard_endpoints_and_error_handling` |
| **NFR-01** | Never optimize costs by ignoring food-safety or stock-life constraints | `policy_simulator.apply_food_safety_constraints` (1-slot zero salvage, `max_batch_capacity` cap) | `test_fr04_fr05_nfr01_nfr03_constraints` |
| **NFR-02** | Every savings estimate must declare costs, assumptions, and time horizon | `policy_simulator.simulate_three_policies` (`cost_and_assumptions`, `time_horizon`) | `reports/policy_simulation_summary.json`, `docs/cost_assumption_sheet.md` |
| **NFR-03** | Allow manual correction of unusual closure days | `data_pipeline.apply_closure_overrides`, `app.py:/api/closure`, `cli.py:closure` | `test_fr04_fr05_nfr01_nfr03_constraints`, `config/closure_overrides.json` |
| **AT-01** | Best-selling item sells out early -> model cannot equate observed sales to unconstrained demand | `CensorAwareRidgeDemandModel` EM E-step + spot-count validation | `test_at01_best_seller_sells_out_early_censoring`, `reports/acceptance_test_evidence.json` |
| **AT-02** | Planned event cancelled -> prep advice responds to changed event feature | `cli.build_next_service_frame`, `app.py:/api/forecast` | `test_at02_planned_event_cancelled_changes_prep` |
| **AT-03** | Mentor changes shortage penalty -> impact on prep quantity & expected cost trade-off | `policy_simulator.compute_unit_economics`, `recommend_prep_quantities` | `test_at03_shortage_penalty_tradeoff`, `reports/figures/fig3_three_policy_cost_tradeoff.png` |
