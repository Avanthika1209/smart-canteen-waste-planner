"""Transparent synthetic dataset & 2-day spot-count generator (SRS Section 05).

Generates immutable raw records in data/raw/:
- canteen_daily_log_raw.csv: 42-day service log with realistic schema noise,
  stock-out censoring, 2 documented disposals, 2 undocumented discrepancies,
  1 unusual closure day (NFR-03), and 1 surprising demand day (Section 08).
- observed_spot_counts.csv: 2 days of manual spot counts validating censoring.
- event_calendar.csv: Mentor-approved campus event and exam calendar.
- synthetic_ground_truth_audit.csv: Audit-only latent unconstrained demand
  (never fed to model training or inference; used only to evaluate uncensoring).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config_loader import PROJECT_ROOT, load_team_variant

ITEM_SLOTS: Dict[str, List[str]] = {
    "ITEM-01": ["lunch", "dinner"],
    "ITEM-02": ["breakfast", "lunch", "dinner"],
    "ITEM-03": ["breakfast", "lunch", "dinner"],
    "ITEM-04": ["lunch", "dinner"],
    "ITEM-05": ["lunch", "dinner"],
    "ITEM-06": ["breakfast", "lunch", "dinner"],
}

BASE_DEMAND: Dict[Tuple[str, str], float] = {
    ("ITEM-01", "lunch"): 115.0,
    ("ITEM-01", "dinner"): 82.0,
    ("ITEM-02", "breakfast"): 44.0,
    ("ITEM-02", "lunch"): 88.0,
    ("ITEM-02", "dinner"): 64.0,
    ("ITEM-03", "breakfast"): 128.0,
    ("ITEM-03", "lunch"): 95.0,
    ("ITEM-03", "dinner"): 108.0,
    ("ITEM-04", "lunch"): 110.0,
    ("ITEM-04", "dinner"): 76.0,
    ("ITEM-05", "lunch"): 78.0,
    ("ITEM-05", "dinner"): 46.0,
    ("ITEM-06", "breakfast"): 145.0,
    ("ITEM-06", "lunch"): 92.0,
    ("ITEM-06", "dinner"): 102.0,
}


def generate_raw_datasets(
    output_dir: Path | str | None = None,
    seed: int = 20261005,
    num_days: int = 42,
) -> Dict[str, Path]:
    """Generate immutable raw canteen logs, event calendar, and 2-day spot counts."""
    raw_dir = Path(output_dir) if output_dir else PROJECT_ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    variant = load_team_variant()
    items_by_id = {it["item_id"]: it for it in variant["items"]}
    rng = np.random.default_rng(seed)

    start_date = date(2026, 9, 1)  # Tuesday

    # Mentor-approved event & exam calendar
    # Exam blocks: Sep 14-18 (Week 2/3) and Oct 5-8 (Week 6 test)
    exam_dates = {
        date(2026, 9, 14) + timedelta(days=i) for i in range(5)
    } | {
        date(2026, 10, 5) + timedelta(days=i) for i in range(4)
    }
    # Campus events: Hackathon, Cultural Fest, Guest Symposium, Alumni Meet, Sports Day
    event_dates = {
        date(2026, 9, 4): "Tech Club Freshers Mixer",
        date(2026, 9, 11): "Department Coding Hackathon",
        date(2026, 9, 19): "Inter-Hostel Cultural Night",
        date(2026, 9, 28): "Robotics Symposium",
        date(2026, 10, 3): "Annual Sports Day",
        date(2026, 10, 9): "Post-Exam Campus Fest",
    }
    closure_date = date(2026, 9, 21)  # NFR-03 unusual maintenance closure
    surprise_date = date(2026, 9, 25)  # Section 08 surprising demand shock day
    spot_count_dates = {date(2026, 9, 14), date(2026, 10, 1)}

    calendar_rows = []
    service_rows = []
    audit_rows = []
    spot_rows = []

    for d_idx in range(num_days):
        curr_date = start_date + timedelta(days=d_idx)
        dow = curr_date.weekday()  # 0=Mon..6=Sun
        is_weekend = dow >= 5
        is_exam = curr_date in exam_dates
        is_event = curr_date in event_dates
        is_closure = curr_date == closure_date
        is_surprise = curr_date == surprise_date

        if is_closure:
            day_type = "closure"
        elif is_exam:
            day_type = "exam"
        elif is_weekend:
            day_type = "weekend"
        else:
            day_type = "weekday"

        # Weather simulation
        rain_prob = 0.25 if d_idx < 28 else 0.30
        rain_flag = 1 if (rng.random() < rain_prob or is_surprise) else 0
        base_temp = 29.0 - 0.08 * d_idx + rng.normal(0, 1.8)
        if rain_flag:
            base_temp -= 3.2
        temp_c = round(float(np.clip(base_temp, 18.0, 36.0)), 1)
        weather = "heavy_rain" if is_surprise else ("rainy" if rain_flag else ("warm" if temp_c > 29.5 else "pleasant"))

        calendar_rows.append(
            {
                "service_date": curr_date.isoformat(),
                "day_of_week": curr_date.strftime("%A"),
                "day_type": day_type,
                "exam_flag": int(is_exam),
                "event_flag": int(is_event),
                "event_name": event_dates.get(curr_date, ""),
                "closure_flag": int(is_closure),
                "weather": weather,
                "temp_c": temp_c,
                "rain_flag": rain_flag,
            }
        )

        for item_id, slots in ITEM_SLOTS.items():
            item_meta = items_by_id[item_id]
            for slot in slots:
                base = BASE_DEMAND[(item_id, slot)]

                # Day-type multipliers
                if is_weekend:
                    day_mult = 0.72 if item_id != "ITEM-04" else 0.85
                elif is_exam:
                    # During exams students stay on campus, heavy coffee/dosa/wrap demand
                    day_mult = 1.18 if item_id in {"ITEM-06", "ITEM-03", "ITEM-02"} else 1.05
                else:
                    day_mult = 1.0

                # Day-of-week subtle wave (Wed/Thu higher, Mon slightly lower)
                dow_mult = 1.0 + 0.05 * np.sin(2 * np.pi * dow / 7.0)

                # Event boost
                event_mult = 1.28 if is_event else 1.0

                # Weather effect: hot days boost Curd Rice; rainy days boost Coffee & Dosa
                weather_mult = 1.0
                if rain_flag:
                    if item_id in {"ITEM-06", "ITEM-03"}:
                        weather_mult = 1.18
                    elif item_id == "ITEM-05":
                        weather_mult = 0.78
                elif temp_c > 30.0 and item_id == "ITEM-05":
                    weather_mult = 1.24

                # Slight positive popularity trend for Paneer Wrap, gentle dip for Pulao
                trend_mult = 1.0 + (0.002 * d_idx if item_id == "ITEM-02" else (-0.001 * d_idx if item_id == "ITEM-01" else 0.0))

                # Surprising demand day (2026-09-25): sudden storm + unscheduled workshop overflow
                surprise_mult = 1.0
                if is_surprise:
                    if item_id in {"ITEM-06", "ITEM-03"} and slot in {"lunch", "dinner"}:
                        surprise_mult = 1.80
                    elif item_id == "ITEM-05":
                        surprise_mult = 0.58
                    else:
                        surprise_mult = 1.22

                mean_demand = base * day_mult * dow_mult * event_mult * weather_mult * trend_mult * surprise_mult

                if is_closure:
                    true_demand = int(rng.poisson(max(3.0, 0.12 * base)))
                    prepared = int(round(0.55 * base))
                else:
                    # Overdispersed demand (Gamma-Poisson)
                    gamma_rate = rng.gamma(shape=22.0, scale=1.0 / 22.0)
                    true_demand = int(max(5, rng.poisson(max(4.0, mean_demand * gamma_rate))))

                    # Manager's historical prep rule: slightly above normal mean,
                    # but under-prepped on peak/event/exam days for best-sellers
                    prep_bias = 1.04 if item_id in {"ITEM-04", "ITEM-03", "ITEM-06"} else 1.14
                    if (is_event or is_exam) and item_id in {"ITEM-04", "ITEM-03", "ITEM-06"}:
                        prep_bias = 0.96
                    prepared = int(
                        max(
                            10,
                            min(
                                item_meta["max_batch_capacity"],
                                round(base * (1.08 if not is_weekend else 0.80) * prep_bias + rng.normal(0, 5)),
                            ),
                        )
                    )

                sold = min(prepared, true_demand)
                leftover = max(0, prepared - sold)
                other_disposal = 0
                disposal_reason = ""
                notes = ""

                # Documented other disposals (FR-01 valid exceptions)
                if curr_date == date(2026, 9, 8) and item_id == "ITEM-01" and slot == "lunch":
                    if leftover < 4:
                        prepared += 4 - leftover
                        leftover = 4
                    other_disposal = 4
                    leftover -= 4
                    disposal_reason = "Serving tray dropped during rush"
                elif curr_date == date(2026, 9, 29) and item_id == "ITEM-02" and slot == "dinner":
                    if leftover < 3:
                        prepared += 3 - leftover
                        leftover = 3
                    other_disposal = 3
                    leftover -= 3
                    disposal_reason = "Quality hold sample discarded"

                # Undocumented reconciliation discrepancies (FR-01 catches these!)
                if curr_date == date(2026, 9, 10) and item_id == "ITEM-03" and slot == "breakfast":
                    prepared += 5
                    notes = "Count sheet smudge"
                elif curr_date == date(2026, 9, 24) and item_id == "ITEM-06" and slot == "lunch":
                    sold = max(0, sold - 4)
                    notes = "POS sync lag suspect"

                if is_surprise:
                    notes = (notes + "; " if notes else "") + "Unscheduled storm + workshop overflow"
                if is_closure:
                    notes = (notes + "; " if notes else "") + "Water-main maintenance half-day closure"

                # Inject minor realistic raw schema noise (fixed by cleaning pipeline, raw kept unchanged)
                raw_slot = slot
                raw_price_band = item_meta["price_band"]
                raw_weather: str | float = weather
                raw_temp: float | None = temp_c

                if d_idx == 2 and item_id == "ITEM-01" and slot == "lunch":
                    raw_slot = "Lunch "
                    raw_price_band = raw_price_band.upper()
                if d_idx == 15 and item_id == "ITEM-02" and slot == "breakfast":
                    raw_slot = "BREAKFAST"
                if d_idx == 18 and item_id == "ITEM-04" and slot == "dinner":
                    raw_weather = ""
                    raw_temp = None
                if d_idx == 33 and item_id == "ITEM-05" and slot == "lunch":
                    raw_temp = None

                service_rows.append(
                    {
                        "service_date": curr_date.isoformat(),
                        "meal_slot": raw_slot,
                        "item_id": item_id,
                        "item_name": item_meta["item_name"],
                        "units_prepared": prepared,
                        "units_sold": sold,
                        "leftover_units": leftover,
                        "other_disposal_units": other_disposal,
                        "disposal_reason": disposal_reason,
                        "price_band": raw_price_band,
                        "event_flag": int(is_event),
                        "day_type": day_type,
                        "exam_flag": int(is_exam),
                        "weather": raw_weather,
                        "temp_c": raw_temp,
                        "rain_flag": rain_flag,
                        "closure_flag": int(is_closure),
                        "notes": notes,
                    }
                )

                audit_rows.append(
                    {
                        "service_date": curr_date.isoformat(),
                        "meal_slot": slot,
                        "item_id": item_id,
                        "units_prepared": prepared,
                        "units_sold": sold,
                        "latent_unconstrained_demand": true_demand,
                        "was_censored_truth": int(true_demand > prepared),
                    }
                )

                # 2 days of observed spot counts (SRS Section 05)
                if curr_date in spot_count_dates and slot in {"breakfast", "lunch"}:
                    was_stocked_out = true_demand >= prepared and leftover == 0
                    turnaways = max(0, true_demand - prepared) if was_stocked_out else 0
                    # Spot observer sees ~85-95% of turnaways during observation window
                    observed_turnaways = int(round(turnaways * rng.uniform(0.85, 0.95))) if turnaways > 0 else 0
                    stockout_time = (
                        "09:40" if (slot == "breakfast" and was_stocked_out)
                        else ("13:15" if (slot == "lunch" and was_stocked_out) else "None")
                    )
                    spot_rows.append(
                        {
                            "service_date": curr_date.isoformat(),
                            "meal_slot": slot,
                            "item_id": item_id,
                            "item_name": item_meta["item_name"],
                            "observer_id": "OBS-MGR-01" if curr_date == date(2026, 9, 14) else "OBS-STU-02",
                            "stockout_observed": int(was_stocked_out),
                            "stockout_time": stockout_time,
                            "queue_turnaways_observed": observed_turnaways,
                            "spot_count_estimated_demand": sold + observed_turnaways,
                        }
                    )

    raw_log_path = raw_dir / "canteen_daily_log_raw.csv"
    spot_path = raw_dir / "observed_spot_counts.csv"
    cal_path = raw_dir / "event_calendar.csv"
    audit_path = raw_dir / "synthetic_ground_truth_audit.csv"

    pd.DataFrame(service_rows).to_csv(raw_log_path, index=False)
    pd.DataFrame(spot_rows).to_csv(spot_path, index=False)
    pd.DataFrame(calendar_rows).to_csv(cal_path, index=False)
    pd.DataFrame(audit_rows).to_csv(audit_path, index=False)

    return {
        "raw_log": raw_log_path,
        "spot_counts": spot_path,
        "event_calendar": cal_path,
        "audit_truth": audit_path,
    }


if __name__ == "__main__":
    paths = generate_raw_datasets()
    for key, val in paths.items():
        print(f"{key}: {val}")
