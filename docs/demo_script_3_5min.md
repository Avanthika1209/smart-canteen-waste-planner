# 3–5 Minute Live Demonstration Script (ML-05 / CP-1 to CP-5)

1. **[0:00 – 0:45] Problem, Data & CP-1 Reconciliation**:
   - Open `reports/reconciled_item_ledger.csv` or Dashboard Section 4 ("Inventory Reconciliation Ledger").
   - Filter by `DISCREPANCY` (2 rows flagged on Sep 10 & Sep 24) and `PASS_WITH_DOCUMENTED_DISPOSAL` (2 rows on Sep 8 & Sep 29).
   - Show `data/raw/observed_spot_counts.csv` confirming stock-out turnaways on censored days (AT-01).

2. **[0:45 – 1:45] CP-2 & CP-3 Forecast Comparison & Uncertainty**:
   - Show `reports/figures/fig1_demand_and_censoring_eda.png` highlighting the Sep 21 NFR-03 closure and Sep 25 surprising storm shock day.
   - Show `reports/figures/fig2_model_comparison_and_intervals.png` and `reports/results_summary_table.csv`: explain why naive baseline fails on censored days and how EM uncensoring + Poisson GLM improves latent MAE and censored-subset MAE while providing calibrated `[P10, P90]` intervals.

3. **[1:45 – 3:15] Live Dashboard Demo — AT-02, AT-03, FR-05 & CP-4 / CP-5**:
   - Launch `python -m canteen_planner.app` and open `http://127.0.0.1:5050`.
   - **AT-02 (Event Cancellation)**: Toggle **Campus Event** ON -> click **Update Prep Advice** -> observe recommended prep units; uncheck **Campus Event** -> click **Update Prep Advice** -> show prep advice dropping immediately.
   - **AT-03 & CP-5 (Vary Shortage Penalty & Perishability)**: Drag **Shortage Penalty Multiplier** slider from `1.0x` to `2.2x` (or change Chicken Biryani Shelf Life from `1` to `2` slots) -> show Critical Ratio, recommended prep units, and 3-policy cost breakdown updating live.
   - **FR-05 (Manager Override)**: Enter a manual override (e.g., `155`) in the Manager Override column and observe recalculated expected waste/shortage costs and stock-out probability.

4. **[3:15 – 4:00] Automated Verification**:
   - Run `pytest -v` in terminal showing all unit, integration, and acceptance tests (`AT-01`, `AT-02`, `AT-03`) passing.
