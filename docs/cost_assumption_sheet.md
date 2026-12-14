# Cost Assumption Sheet (NFR-01 & NFR-02)

All cost and savings estimates in **ML-05: Smart Canteen Food Waste Planner** explicitly declare unit costs, salvage assumptions, shortage penalties, food-safety bounds, and evaluation horizon.

## 1. Per-Item Cost & Shelf-Life Matrix (`config/team_variant.json`)

| Item ID | Item Name | Price Band | Unit Cost (₹) | Selling Price (₹) | Disposal Cost (₹) | Goodwill Penalty (₹) | Shelf Life (Slots) | Max Batch Cap | Waste Cost/Unit (₹) | Shortage Cost/Unit (₹) | Critical Ratio |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ITEM-01` | Veg Pulao Bowl | medium | 32.00 | 65.00 | 3.00 | 20.00 | 1 | 240 | 35.00 | 53.00 | 0.6023 |
| `ITEM-02` | Paneer Wrap | high | 45.00 | 90.00 | 4.00 | 25.00 | 1 | 180 | 49.00 | 70.00 | 0.5882 |
| `ITEM-03` | Masala Dosa | low | 18.00 | 45.00 | 2.00 | 18.00 | 1 | 260 | 20.00 | 45.00 | 0.6923 |
| `ITEM-04` | Chicken Biryani | high | 68.00 | 130.00 | 6.00 | 35.00 | 1 | 190 | 74.00 | 97.00 | 0.5673 |
| `ITEM-05` | Curd Rice Cup | low | 16.00 | 38.00 | 2.00 | 12.00 | 1 | 200 | 18.00 | 34.00 | 0.6538 |
| `ITEM-06` | Filter Coffee & Bun | low | 14.00 | 35.00 | 1.50 | 14.00 | 2 | 280 | 12.00 | 35.00 | 0.7447 |

## 2. Explicit Economic Formulas & NFR-01 Constraints
- **Waste Cost per Unsold Unit**: `unit_cost + disposal_cost - salvage_value`
  - **NFR-01 Perishability Rule**: `salvage_value = 0.0` for all `shelf_life_slots = 1` items (no leftover carryover across meal services). Only `ITEM-06` (`shelf_life_slots = 2`) recovers a conservative `0.25 * unit_cost = ₹3.50` component credit.
- **Shortage (Lost-Sales) Cost per Unmet Unit**: `(selling_price - unit_cost) + goodwill_penalty * shortage_penalty_multiplier`
- **Critical Ratio**: `CR = shortage_cost / (shortage_cost + waste_cost)`
- **Evaluation Time Horizon (NFR-02)**: 7-day holdout week (`2026-10-06` through `2026-10-12`, 105 item-slot services).
- **Declared Savings (1.0x Shortage Multiplier)**:
  - Policy 1 (Naive Rolling Baseline): Total mismatch cost = **₹114,176** (Waste ₹28,526 + Lost Sales ₹85,650, Fill Rate 82.22%)
  - Policy 2 (Conservative Zero-Waste P25): Total mismatch cost = **₹110,838** (Waste ₹18,922 + Lost Sales ₹91,916, Fill Rate 81.34%)
  - Policy 3 (Censor-Aware Newsvendor ML): Total mismatch cost = **₹94,602** (Waste ₹41,192 + Lost Sales ₹53,410, Fill Rate 88.86%)
  - **Net Savings vs Naive Baseline**: **₹19,574 (17.14%) per week**.
