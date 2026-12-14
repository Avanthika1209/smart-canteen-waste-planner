# Experiment Journal & Checkpoint Log (Tasks T3, T4, T5, T7 | CP-1..CP-5)

## 1. Data & EDA Findings (T2 / T3 / CP-1 / CP-2)
- **Raw Dataset**: `data/raw/canteen_daily_log_raw.csv` (630 rows, 42 days: `2026-09-01` to `2026-10-12`) + `data/raw/observed_spot_counts.csv` (2 days: `2026-09-14`, `2026-10-01`). Raw files are kept immutable.
- **Cleaning Log (`reports/cleaning_and_reconciliation_log.json`)**:
  - Standardized 2 `meal_slot` casing/whitespace rows (`"Lunch "`, `"BREAKFAST"`) and 1 `price_band` (`"HIGH"`).
  - Imputed 2 missing `temp_c` values (same-day median) and 1 missing `weather` string (same-day mode).
- **FR-01 Inventory Reconciliation (CP-1)**:
  - `626` rows `PASS` (`prepared == sold + leftover`), `2` rows `PASS_WITH_DOCUMENTED_DISPOSAL` (`2026-09-08 ITEM-01 lunch`, `2026-09-29 ITEM-02 dinner`), and `2` rows flagged as `DISCREPANCY` (`2026-09-10 ITEM-03 breakfast`, diff=5; `2026-09-24 ITEM-06 lunch`, diff=4).
- **Censoring & Surprising Demand Day (Section 08)**:
  - Overall stock-out censoring rate: **39.02%** (`240 / 615` active rows), peaking at **54.9%** for Chicken Biryani (`ITEM-04`) and **50.4%** for Masala Dosa (`ITEM-03`).
  - **NFR-03 Closure Override**: `2026-09-21` (15 rows) marked as closure due to campus water-main maintenance and excluded from training/lags.
  - **Surprising Demand Day**: `2026-09-25` saw an unscheduled storm + workshop overflow pushing Filter Coffee & Masala Dosa demand +80% while chilled Curd Rice dropped ~42%.

## 2. Chronological Modeling Iterations (T4 / CP-3)
- **Split**: `train` = Days 1–28 (`420` rows), `val` = Days 29–35 (`105` rows), `test` = Days 36–42 (`105` rows). All lag features (`lag_1_sales`, `rolling_7d_mean`, `rolling_7d_censor_rate`) use strictly causal `shift(1)` per `(item_id, meal_slot)`, and `FeaturePreprocessor` fits scaling/encoding exclusively on `train`.
- **Iteration 1 (Additive Features without `item_slot` interaction)**: Underfit slot-specific item profiles (e.g., Paneer Wrap breakfast vs lunch).
- **Iteration 2 (Added `item_slot_key` interaction + 4-iter EM Truncated-Normal Uncensoring)**:
  - Holdout Test Results (`reports/results_summary_table.csv`):
    - `SeasonalRollingBaseline`: Latent MAE `24.136`, Latent RMSE `32.179`, Censored-Subset MAE `35.700`
    - `CensorAwareRidge`: Latent MAE `22.384`, Latent RMSE `29.121`, Censored-Subset MAE `31.030`
    - `PoissonGLM` *(Selected via Val RMSE)*: Latent MAE **`22.012`**, Latent RMSE **`28.283`**, Censored-Subset MAE **`28.912`**

## 3. Acceptance Test Summary (T5 / CP-4 / CP-5)
- **AT-01**: On 31 censored training services for `ITEM-04` Chicken Biryani, mean observed sales = `90.10` units while EM uncensored target = `104.73` units (`+14.64` uplift). **PASS**.
- **AT-02**: Cancelling a planned lunch event (`event_flag: 1 -> 0`) drops recommended prep from `787` to `671` units (`-116` units). **PASS**.
- **AT-03**: Raising shortage penalty multiplier (`0.3x -> 2.5x`) increases recommended lunch prep (`656 -> 693` units) and shifts expected waste (`₹1,326.83 -> ₹2,160.45`) vs shortage trade-off. **PASS**.
