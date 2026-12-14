# Smart Canteen Food Waste Planner (ML-05)

**Focus**: Demand Forecast + Decision Analytics | **Team**: `TEAM-ML05-A1` | **Model Version**: `v1.0.0`

> *"How much of each menu item should a campus canteen prepare to reduce waste without causing frequent stock-outs?"*

## Features & SRS Compliance
- **FR-01 (Inventory Reconciliation)**: Verifies `units_prepared = units_sold + leftover_units` (accounting for documented disposals) and flags undocumented discrepancies in [`reports/reconciled_item_ledger.csv`](reports/reconciled_item_ledger.csv).
- **FR-02 (Baseline & ML Forecasting)**: Compares `SeasonalRollingBaseline` against `CensorAwareRidgeDemandModel` and `CensorAwarePoissonGLM` using a strict chronological split (`28d train / 7d val / 7d test`) with zero target leakage.
- **FR-03 & AT-01 (Stock-Out Censoring & Safe Prep Rules)**: Uses 4-iteration truncated-normal Expectation-Maximization (EM) uncensoring so stock-outs are never equated with unconstrained demand, combined with Newsvendor Critical Ratio optimization.
- **FR-04 (Three-Policy Cost Simulator)**: Simulates `Policy 1: Naive Rolling Baseline`, `Policy 2: Conservative Zero-Waste (P25)`, and `Policy 3: Censor-Aware Newsvendor (ML)` across a 7-day holdout horizon (**₹19,574 / 17.14% net weekly savings**).
- **FR-05 (Per-Item Uncertainty & Manager Override)**: Delivers `[P10, P50, P90]` forecast intervals and live per-item manager overrides in both the Flask Dashboard and CLI.
- **NFR-01..03 (Safety, Transparency & Closures)**: Enforces 1-slot perishability zero-salvage and `max_batch_capacity` caps (zero automated food-safety judgments), declares all cost/horizon assumptions, and supports manual closure day overrides (`2026-09-21`).

## Project Structure
```text
smart-canteen-waste-planner/
├── config/
│   ├── team_variant.json          # Item catalog, unit costs, prices, shelf-life & split config
│   └── closure_overrides.json     # NFR-03 manual closure day overrides
├── data/
│   ├── source_manifest.json       # Dataset provenance & CC-BY-4.0 license statement
│   ├── raw/                       # Immutable raw logs, 2-day spot counts & event calendar
│   └── cleaned/                   # Cleaned & reconciled dataset
├── docs/                          # T1 use-case, experiment journal, cost sheet, demo script, AI disclosure
├── models/                        # Saved versioned model bundle (v1.0.0) & metadata
├── reports/                       # final_report.pdf, figures/*.png, ledger, results & AT evidence
├── src/canteen_planner/           # Source package, Flask web dashboard & CLI
└── tests/                         # Pytest suite covering FR-01..05, NFR-01..03, AT-01..03
```

## Quickstart Setup & Usage

### 1. Environment Setup
```bash
pip install -r requirements.txt
# or: conda env create -f environment.yml && conda activate smart-canteen-planner
```

### 2. Run Full Pipeline & Generate Reports
```powershell
$env:PYTHONPATH="src"
python -m canteen_planner.pipeline_runner
python -m canteen_planner.reporting
```

### 3. Launch Manager Dashboard (Web UI)
```powershell
$env:PYTHONPATH="src"
python -m canteen_planner.app
# Open http://127.0.0.1:5050 — redirects to /login first
```
**Demo Accounts:**
- **Canteen Manager**: `manager` / `canteen-mgr`
- **Mentor / Evaluator**: `mentor` / `canteen-mentor`

### 4. CLI Commands
```powershell
$env:PYTHONPATH="src"
python -m canteen_planner.cli forecast --date 2026-10-13 --slot lunch --event-flag 1 --shortage-mult 1.2 --override ITEM-04=155
python -m canteen_planner.cli simulate --shortage-mult 1.5
python -m canteen_planner.cli closure --date 2026-10-15 --slot ALL --reason "Maintenance shutdown"
```

### 5. Run Verification & Acceptance Tests (AT-01..AT-03)
```bash
pytest -v
```

### 6. Push to GitHub & Deploy Live (Render / Railway / Docker)
> Note: GitHub hosts the code repository; to run the live Python Flask dashboard online, connect your GitHub repo to Render (using `render.yaml`), Railway (using `Procfile`), or Docker (`Dockerfile`).

```powershell
git remote add origin https://github.com/<your-username>/smart-canteen-waste-planner.git
git push -u origin main
```
Then on [Render](https://render.com): **New + -> Blueprint (or Web Service)** -> select your GitHub repo -> Render automatically detects `render.yaml` (`gunicorn wsgi:app`).
