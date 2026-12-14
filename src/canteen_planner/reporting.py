"""Visualization, acceptance-test evidence, and 8-section Final PDF Report generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .cli import build_next_service_frame
from .config_loader import PROJECT_ROOT, load_team_variant
from .data_pipeline import clean_and_reconcile
from .modeling import MODEL_VERSION, compute_lag_features, load_saved_bundle
from .policy_simulator import recommend_prep_quantities, simulate_three_policies


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def generate_eda_chart(cleaned_df: pd.DataFrame, out_path: Path) -> None:
    """Fig 1: Daily aggregate sales vs prepared units + by-item censoring rates."""
    W, H = 1600, 920
    img = Image.new("RGB", (W, H), "#ffffff")
    d = ImageDraw.Draw(img)
    f_title = _load_font(28, bold=True)
    f_sub = _load_font(18, bold=False)
    f_ax = _load_font(15, bold=False)
    f_bold = _load_font(16, bold=True)

    d.text((50, 28), "Figure 1: Daily Canteen Demand vs Prepared Units & Per-Item Stock-Out Censoring", fill="#0f172a", font=f_title)
    d.text((50, 64), "6-Week Service Log (42 Days): Highlighting NFR-03 Closure (Sep 21) and Surprising Storm Shock (Sep 25)", fill="#475569", font=f_sub)

    # Top panel: Time series of daily totals
    px0, py0, px1, py1 = 90, 120, 1530, 490
    d.rectangle([px0, py0, px1, py1], outline="#cbd5e1", width=2)

    daily = (
        cleaned_df.groupby("service_date_str", as_index=False)
        .agg(
            sold=("units_sold", "sum"),
            prepared=("units_prepared", "sum"),
            censored=("is_censored", "sum"),
            closure=("is_closure_excluded", "max"),
        )
        .sort_values("service_date_str")
    )
    max_y = max(1800, float(daily[["sold", "prepared"]].max().max()) * 1.12)

    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = int(py1 - frac * (py1 - py0))
        d.line([(px0, y), (px1, y)], fill="#e2e8f0", width=1)
        d.text((22, y - 9), f"{int(frac * max_y)}", fill="#475569", font=f_ax)

    n = len(daily)
    xs = [int(px0 + 20 + i * (px1 - px0 - 40) / max(1, n - 1)) for i in range(n)]
    pts_prep = [(xs[i], int(py1 - (row["prepared"] / max_y) * (py1 - py0))) for i, (_, row) in enumerate(daily.iterrows())]
    pts_sold = [(xs[i], int(py1 - (row["sold"] / max_y) * (py1 - py0))) for i, (_, row) in enumerate(daily.iterrows())]

    # Train / Val / Test split shading
    split_x1 = xs[27]
    split_x2 = xs[34]
    d.rectangle([split_x1, py0 + 1, split_x2, py1 - 1], fill="#f8fafc")
    d.rectangle([split_x2, py0 + 1, px1 - 1, py1 - 1], fill="#f0fdfa")
    d.line([(split_x1, py0), (split_x1, py1)], fill="#64748b", width=2)
    d.line([(split_x2, py0), (split_x2, py1)], fill="#0f766e", width=2)
    d.text((px0 + 12, py0 + 8), "Train (28d)", fill="#334155", font=f_bold)
    d.text((split_x1 + 10, py0 + 8), "Val (7d)", fill="#334155", font=f_bold)
    d.text((split_x2 + 10, py0 + 8), "Holdout Test (7d)", fill="#0f766e", font=f_bold)

    d.line(pts_prep, fill="#94a3b8", width=3)
    d.line(pts_sold, fill="#0f766e", width=4)

    for i, (_, row) in enumerate(daily.iterrows()):
        if row["service_date_str"] == "2026-09-21":
            d.ellipse([pts_sold[i][0] - 6, pts_sold[i][1] - 6, pts_sold[i][0] + 6, pts_sold[i][1] + 6], fill="#dc2626")
            d.text((pts_sold[i][0] - 55, pts_sold[i][1] - 28), "Closure (Sep 21)", fill="#dc2626", font=f_ax)
        elif row["service_date_str"] == "2026-09-25":
            d.ellipse([pts_sold[i][0] - 6, pts_sold[i][1] - 6, pts_sold[i][0] + 6, pts_sold[i][1] + 6], fill="#d97706")
            d.text((pts_sold[i][0] - 70, pts_sold[i][1] - 28), "Shock Day (Sep 25)", fill="#b45309", font=f_ax)
        if i % 5 == 0:
            d.text((xs[i] - 22, py1 + 8), row["service_date_str"][5:], fill="#475569", font=f_ax)

    # Legend placed cleanly in top-left Train space away from Val/Test labels
    d.rectangle([px0 + 140, py0 + 6, px0 + 540, py0 + 36], fill="#ffffff", outline="#e2e8f0")
    d.line([(px0 + 152, py0 + 21), (px0 + 188, py0 + 21)], fill="#0f766e", width=4)
    d.text((px0 + 196, py0 + 11), "Units Sold", fill="#0f172a", font=f_ax)
    d.line([(px0 + 310, py0 + 21), (px0 + 346, py0 + 21)], fill="#94a3b8", width=3)
    d.text((px0 + 354, py0 + 11), "Units Prepared", fill="#0f172a", font=f_ax)

    # Bottom panel: Per-item censoring rate bar chart
    bx0, by0, bx1, by1 = 90, 560, 1530, 860
    d.rectangle([bx0, by0, bx1, by1], outline="#cbd5e1", width=2)
    d.text((bx0 + 12, by0 + 10), "Stock-Out Censoring Rate by Menu Item (% of active services with 0 leftovers)", fill="#0f172a", font=f_bold)

    active = cleaned_df[~cleaned_df["is_closure_excluded"]]
    by_item = (
        active.groupby(["item_id", "item_name"], as_index=False)["is_censored"]
        .mean()
        .sort_values("is_censored", ascending=False)
    )
    bar_w = 130
    gap = 90
    start_x = bx0 + 75
    for idx, (_, row) in enumerate(by_item.iterrows()):
        rate = float(row["is_censored"]) * 100.0
        x0 = start_x + idx * (bar_w + gap)
        x1 = x0 + bar_w
        bh = int((rate / 80.0) * (by1 - by0 - 80))
        y0 = by1 - 35 - bh
        color = "#dc2626" if rate >= 45 else ("#d97706" if rate >= 30 else "#0f766e")
        d.rectangle([x0, y0, x1, by1 - 35], fill=color)
        d.text((x0 + 38, y0 - 22), f"{rate:.1f}%", fill="#0f172a", font=f_bold)
        d.text((x0 - 8, by1 - 28), row["item_name"][:20], fill="#334155", font=f_ax)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def generate_model_comparison_chart(
    metrics_summary: Dict[str, Any],
    holdout_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Fig 2: Model error comparison (Latent MAE, RMSE, Censored MAE) & Item Forecast Intervals."""
    W, H = 1600, 900
    img = Image.new("RGB", (W, H), "#ffffff")
    d = ImageDraw.Draw(img)
    f_title = _load_font(28, bold=True)
    f_sub = _load_font(18, bold=False)
    f_ax = _load_font(15, bold=False)
    f_bold = _load_font(16, bold=True)

    d.text((50, 28), "Figure 2: Holdout Forecast Evaluation & Per-Item Uncertainty Intervals", fill="#0f172a", font=f_title)
    d.text((50, 64), "Left: Holdout Test Errors vs True Unconstrained Demand | Right: Item-Level 80% Intervals (Oct 9 Event Day)", fill="#475569", font=f_sub)

    # Left panel: Model Comparison Bars
    lx0, ly0, lx1, ly1 = 70, 130, 770, 820
    d.rectangle([lx0, ly0, lx1, ly1], outline="#cbd5e1", width=2)
    d.text((lx0 + 18, ly0 + 12), "Holdout Test Error Comparison (Units - Lower is Better)", fill="#0f172a", font=f_bold)

    test_m = metrics_summary["test"]
    models = [
        ("Baseline", "baseline", "#94a3b8"),
        ("Censor Ridge", "censor_aware_ridge", "#2563eb"),
        ("Poisson GLM", "poisson_glm", "#0f766e"),
    ]
    metric_keys = [
        ("Latent MAE", "latent_demand_mae"),
        ("Latent RMSE", "latent_demand_rmse"),
        ("Censored MAE", "censored_subset_mae"),
    ]
    max_err = 42.0
    for g_idx, (m_label, m_key) in enumerate(metric_keys):
        gx = lx0 + 75 + g_idx * 220
        d.text((gx + 22, ly1 - 35), m_label, fill="#0f172a", font=f_bold)
        for b_idx, (name, mod_key, col) in enumerate(models):
            val = float(test_m[mod_key][m_key])
            bx0 = gx + b_idx * 52
            bx1 = bx0 + 44
            bh = int((val / max_err) * (ly1 - ly0 - 130))
            by0 = ly1 - 55 - bh
            d.rectangle([bx0, by0, bx1, ly1 - 55], fill=col)
            d.text((bx0 + 3, by0 - 20), f"{val:.1f}", fill="#0f172a", font=f_ax)

    # Legend left
    for idx, (name, _, col) in enumerate(models):
        lx = lx0 + 40 + idx * 210
        d.rectangle([lx, ly0 + 48, lx + 20, ly0 + 66], fill=col)
        d.text((lx + 28, ly0 + 47), name, fill="#0f172a", font=f_ax)

    # Right panel: Per-item prediction intervals on Oct 9 Lunch (Event Day)
    rx0, ry0, rx1, ry1 = 820, 130, 1540, 820
    d.rectangle([rx0, ry0, rx1, ry1], outline="#cbd5e1", width=2)
    d.text((rx0 + 18, ry0 + 12), "Oct 9 Lunch (Campus Fest): Forecast [P10-P90] vs Actual Demand", fill="#0f172a", font=f_bold)

    oct9 = holdout_df[(holdout_df["service_date_str"] == "2026-10-09") & (holdout_df["meal_slot"] == "lunch")].merge(
        audit_df,
        left_on=["service_date_str", "meal_slot", "item_id"],
        right_on=["service_date", "meal_slot", "item_id"],
        how="left",
    ).sort_values("item_id")

    max_u = max(200.0, float(oct9[["pred_p90", "latent_unconstrained_demand"]].max().max()) * 1.1)
    for idx, (_, row) in enumerate(oct9.iterrows()):
        y_center = ry0 + 88 + idx * 94
        d.text((rx0 + 18, y_center - 10), row["item_name"][:20], fill="#0f172a", font=f_bold)
        bar_x0 = rx0 + 190
        bar_x1 = rx1 - 40
        span = bar_x1 - bar_x0

        def x_map(v: float) -> int:
            return int(bar_x0 + (min(max_u, max(0.0, v)) / max_u) * span)

        x_p10 = x_map(float(row["pred_p10"]))
        x_p50 = x_map(float(row["pred_p50"]))
        x_p90 = x_map(float(row["pred_p90"]))
        x_act = x_map(float(row["latent_unconstrained_demand"]))

        d.line([(bar_x0, y_center), (bar_x1, y_center)], fill="#e2e8f0", width=2)
        d.line([(x_p10, y_center), (x_p90, y_center)], fill="#0f766e", width=8)
        d.ellipse([x_p50 - 7, y_center - 7, x_p50 + 7, y_center + 7], fill="#0f172a")
        d.rectangle([x_act - 6, y_center - 6, x_act + 6, y_center + 6], fill="#dc2626")
        d.text((bar_x0, y_center + 14), f"P50={row['pred_p50']:.0f} [{row['pred_p10']:.0f}-{row['pred_p90']:.0f}] | True={row['latent_unconstrained_demand']:.0f}", fill="#475569", font=f_ax)

    d.ellipse([rx0 + 20, ry1 - 40, rx0 + 34, ry1 - 26], fill="#0f172a")
    d.text((rx0 + 42, ry1 - 42), "Forecast P50 (80% Band in Teal)", fill="#0f172a", font=f_ax)
    d.rectangle([rx0 + 360, ry1 - 39, rx0 + 374, ry1 - 25], fill="#dc2626")
    d.text((rx0 + 382, ry1 - 42), "Actual Unconstrained Demand", fill="#0f172a", font=f_ax)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def generate_policy_tradeoff_chart(
    sim_report: Dict[str, Any],
    holdout_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Fig 3: 3-Policy Stacked Waste vs Lost-Sales Cost + Shortage Penalty Sensitivity."""
    W, H = 1600, 900
    img = Image.new("RGB", (W, H), "#ffffff")
    d = ImageDraw.Draw(img)
    f_title = _load_font(28, bold=True)
    f_sub = _load_font(18, bold=False)
    f_ax = _load_font(15, bold=False)
    f_bold = _load_font(16, bold=True)

    d.text((50, 28), "Figure 3: Three-Policy Cost Trade-Off & Shortage Penalty Sensitivity (FR-04 / AT-03)", fill="#0f172a", font=f_title)
    d.text((50, 64), "7-Day Holdout Horizon (INR): Comparing Waste Cost vs Lost-Sales Cost and Shortage Multiplier Impact", fill="#475569", font=f_sub)

    # Left: Stacked bar chart of 3 policies
    lx0, ly0, lx1, ly1 = 70, 130, 770, 820
    d.rectangle([lx0, ly0, lx1, ly1], outline="#cbd5e1", width=2)
    d.text((lx0 + 18, ly0 + 12), "7-Day Mismatch Cost Breakdown by Policy (INR)", fill="#0f172a", font=f_bold)

    policies = sim_report["policies"]
    max_cost = max(p["total_mismatch_cost_inr"] for p in policies) * 1.18
    labels_short = ["Naive Baseline", "Zero-Waste P25", "Censor Newsvendor"]
    for idx, p in enumerate(policies):
        bx0 = lx0 + 85 + idx * 210
        bx1 = bx0 + 115
        w_h = int((p["waste_cost_inr"] / max_cost) * (ly1 - ly0 - 150))
        s_h = int((p["lost_sales_cost_inr"] / max_cost) * (ly1 - ly0 - 150))
        base_y = ly1 - 65
        d.rectangle([bx0, base_y - w_h, bx1, base_y], fill="#f59e0b")
        d.rectangle([bx0, base_y - w_h - s_h, bx1, base_y - w_h], fill="#ef4444")
        d.text((bx0 + 5, base_y - w_h - s_h - 24), f"Rs.{p['total_mismatch_cost_inr']:,.0f}", fill="#0f172a", font=f_bold)
        d.text((bx0 - 8, base_y + 10), labels_short[idx], fill="#0f172a", font=f_ax)
        d.text((bx0 + 5, base_y + 30), f"Fill: {p['fill_rate_pct']}%", fill="#0f766e", font=f_ax)

    d.rectangle([lx0 + 40, ly0 + 48, lx0 + 60, ly0 + 66], fill="#f59e0b")
    d.text((lx0 + 68, ly0 + 47), "Waste Cost", fill="#0f172a", font=f_ax)
    d.rectangle([lx0 + 210, ly0 + 48, lx0 + 230, ly0 + 66], fill="#ef4444")
    d.text((lx0 + 238, ly0 + 47), "Lost-Sales & Shortage Cost", fill="#0f172a", font=f_ax)

    # Right: Shortage Penalty Sensitivity Curve (0.3x to 2.5x)
    rx0, ry0, rx1, ry1 = 820, 130, 1540, 820
    d.rectangle([rx0, ry0, rx1, ry1], outline="#cbd5e1", width=2)
    d.text((rx0 + 18, ry0 + 12), "AT-03 Sensitivity: Prep Qty & Cost vs Shortage Penalty Multiplier", fill="#0f172a", font=f_bold)

    mults = [0.3, 0.6, 1.0, 1.5, 2.0, 2.5]
    sens = []
    for m in mults:
        s = simulate_three_policies(holdout_df, audit_truth_df=audit_df, shortage_penalty_multiplier=m)
        p3 = s["policies"][2]
        sens.append((m, p3["total_prepared_units"], p3["waste_cost_inr"], p3["lost_sales_cost_inr"]))

    max_q = max(x[1] for x in sens) * 1.08
    min_q = min(x[1] for x in sens) * 0.92
    pts = []
    for i, (m, q_tot, wc, sc) in enumerate(sens):
        px = int(rx0 + 70 + i * (rx1 - rx0 - 140) / (len(sens) - 1))
        py = int(ry1 - 80 - ((q_tot - min_q) / max(1.0, max_q - min_q)) * (ry1 - ry0 - 190))
        pts.append((px, py))
        d.text((px - 18, ry1 - 55), f"{m:.1f}x", fill="#0f172a", font=f_bold)
        d.text((px - 32, py - 24), f"{q_tot}u", fill="#0f766e", font=f_bold)

    d.line(pts, fill="#0f766e", width=4)
    for px, py in pts:
        d.ellipse([px - 7, py - 7, px + 7, py + 7], fill="#0f172a")

    d.text((rx0 + 160, ry1 - 28), "Shortage Penalty Multiplier (Goodwill Weight)", fill="#475569", font=f_ax)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def generate_acceptance_evidence() -> Dict[str, Any]:
    """Run AT-01, AT-02, AT-03 programmatically and store verifiable evidence log."""
    cleaned_df, cleaning_summary = clean_and_reconcile(save_outputs=False)
    featured = compute_lag_features(cleaned_df)
    bundle = load_saved_bundle(MODEL_VERSION)

    # AT-01
    train_df = featured[featured["split"] == "train"]
    active_train = train_df[~train_df["is_closure_excluded"]].reset_index(drop=True)
    em_targets = bundle.ridge_model.uncensored_train_targets_
    cens_mask = (active_train["item_id"] == "ITEM-04") & (active_train["is_censored"])
    obs_mean = float(active_train.loc[cens_mask, "units_sold"].mean())
    rec_mean = float(em_targets[cens_mask.to_numpy()].mean())
    at01 = {
        "case": "AT-01",
        "condition": "Best-selling item (ITEM-04 Chicken Biryani) sells out early",
        "censored_train_services": int(cens_mask.sum()),
        "mean_observed_sales": round(obs_mean, 2),
        "mean_em_uncensored_target": round(rec_mean, 2),
        "uplift_units": round(rec_mean - obs_mean, 2),
        "passed": rec_mean > obs_mean,
    }

    # AT-02
    f_ev1 = build_next_service_frame("2026-10-13", "lunch", "weekday", event_flag=1, exam_flag=0, rain_flag=0, temp_c=27.0)
    f_ev0 = build_next_service_frame("2026-10-13", "lunch", "weekday", event_flag=0, exam_flag=0, rain_flag=0, temp_c=27.0)
    fc1 = bundle.predict_with_uncertainty(f_ev1)
    fc1["baseline_pred"] = bundle.baseline.predict(f_ev1)
    fc0 = bundle.predict_with_uncertainty(f_ev0)
    fc0["baseline_pred"] = bundle.baseline.predict(f_ev0)
    r1 = recommend_prep_quantities(fc1)
    r0 = recommend_prep_quantities(fc0)
    at02 = {
        "case": "AT-02",
        "condition": "Planned campus event cancelled (event_flag: 1 -> 0)",
        "prep_with_event_units": int(r1["policy_newsvendor_qty"].sum()),
        "prep_cancelled_event_units": int(r0["policy_newsvendor_qty"].sum()),
        "delta_units": int(r0["policy_newsvendor_qty"].sum() - r1["policy_newsvendor_qty"].sum()),
        "passed": int(r0["policy_newsvendor_qty"].sum()) < int(r1["policy_newsvendor_qty"].sum()),
    }

    # AT-03
    r_low = recommend_prep_quantities(fc0, shortage_penalty_multiplier=0.3)
    r_high = recommend_prep_quantities(fc0, shortage_penalty_multiplier=2.5)
    at03 = {
        "case": "AT-03",
        "condition": "Mentor changes shortage penalty multiplier (0.3x -> 2.5x)",
        "low_penalty_prep_units": int(r_low["policy_newsvendor_qty"].sum()),
        "high_penalty_prep_units": int(r_high["policy_newsvendor_qty"].sum()),
        "low_penalty_exp_waste_inr": round(float(r_low["expected_waste_cost"].sum()), 2),
        "high_penalty_exp_waste_inr": round(float(r_high["expected_waste_cost"].sum()), 2),
        "low_penalty_exp_shortage_inr": round(float(r_low["expected_shortage_cost"].sum()), 2),
        "high_penalty_exp_shortage_inr": round(float(r_high["expected_shortage_cost"].sum()), 2),
        "passed": int(r_high["policy_newsvendor_qty"].sum()) > int(r_low["policy_newsvendor_qty"].sum()),
    }

    ev = {"acceptance_tests": [at01, at02, at03], "cleaning_reconciliation": cleaning_summary["reconciliation_summary"]}
    with (PROJECT_ROOT / "reports" / "acceptance_test_evidence.json").open("w", encoding="utf-8") as f:
        json.dump(ev, f, indent=2)
    return ev


def build_final_pdf_report(
    variant: Dict[str, Any],
    cleaning_summary: Dict[str, Any],
    model_meta: Dict[str, Any],
    sim_report: Dict[str, Any],
    acceptance_ev: Dict[str, Any],
    holdout_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    fig1: Path,
    fig2: Path,
    fig3: Path,
    out_pdf: Path,
) -> None:
    """Generate mandatory 8-section Final Report PDF (SRS Section 12)."""
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
    )
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1Custom", parent=styles["Heading1"], fontSize=15, textColor=colors.HexColor("#0f172a"), spaceAfter=8, spaceBefore=12)
    h2 = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=11.5, textColor=colors.HexColor("#0f766e"), spaceAfter=5, spaceBefore=8)
    body = ParagraphStyle("BodyCustom", parent=styles["BodyText"], fontSize=9.5, leading=13.5, spaceAfter=6)

    def make_table(rows: List[List[Any]], col_widths: List[float] | None = None) -> Table:
        t = Table(rows, colWidths=col_widths, repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        return t

    story: List[Any] = []

    # 1. Cover & Abstract
    story.append(Paragraph("CYBERNAUT EDTECH · PROJECT ML-05 · FINAL EVIDENCE REPORT", h2))
    story.append(Paragraph(f"{variant['project_title']}", ParagraphStyle("TitleBig", parent=styles["Title"], fontSize=22, textColor=colors.HexColor("#0f172a"), alignment=0)))
    story.append(Spacer(1, 6))
    cover_rows = [
        ["Field", "Value"],
        ["Project Code & Focus", "ML-05 | Demand Forecast + Decision Analytics"],
        ["Team / Student IDs", f"{variant['team_id']} | {', '.join(variant['student_ids'])}"],
        ["Mentor", variant["mentor_name"]],
        ["Assigned Variant", variant["variant_name"]],
        ["Model Artifact Version", f"{model_meta['version']} ({model_meta['selected_model']})"],
    ]
    story.append(make_table(cover_rows, [5.2 * cm, 11.8 * cm]))
    story.append(Spacer(1, 10))
    story.append(Paragraph("1. Abstract", h1))
    abstract_text = (
        "Campus canteens face asymmetric daily prep risk: overproducing short-shelf-life perishables causes direct disposal loss, "
        "whereas underproducing popular items triggers early stock-outs, lost revenue, and student dissatisfaction. This project implements "
        "an end-to-end Smart Canteen Food Waste Planner (ML-05) combining strict inventory reconciliation (FR-01), right-censoring detection "
        "with Expectation-Maximization demand reconstruction (FR-03/AT-01), seasonal and ML demand forecasting (FR-02), per-item 80% uncertainty "
        "intervals, and a Newsvendor decision simulator (FR-04/FR-05). Evaluated on a 42-day service dataset (630 item-slot records plus 2-day "
        "observational spot counts) with strict chronological splitting (28d train / 7d validation / 7d holdout), the selected Poisson GLM "
        f"reduces latent unconstrained demand MAE from {model_meta['metrics_summary']['test']['baseline']['latent_demand_mae']} units (baseline) "
        f"to {model_meta['metrics_summary']['test'][model_meta['selected_model']]['latent_demand_mae']} units and cuts censored stock-out MAE from "
        f"{model_meta['metrics_summary']['test']['baseline']['censored_subset_mae']} to {model_meta['metrics_summary']['test'][model_meta['selected_model']]['censored_subset_mae']} units. "
        f"Across the 7-day holdout horizon, the Censor-Aware Newsvendor policy reduces total mismatch cost by INR {sim_report['net_savings_vs_naive_baseline_inr']:,.0f} "
        f"({sim_report['net_savings_vs_naive_baseline_pct']}%) relative to naive rolling prep while honoring NFR-01 food-safety and NFR-03 closure rules."
    )
    story.append(Paragraph(abstract_text, body))

    # 2. Problem & Objectives
    story.append(Paragraph("2. Problem & Objectives", h1))
    story.append(Paragraph(
        "Core Decision Question: How much of each menu item should a campus canteen prepare per meal slot to minimize food waste "
        "without causing frequent stock-outs across shifting exam schedules, weather, campus events, and item popularity?",
        body,
    ))
    story.append(Paragraph(
        "Stakeholders & Decision User: Canteen Kitchen Manager (daily prep sheet & override user), Storekeeper (inventory reconciliation), "
        "and Campus Operations Lead (cost & waste auditing). Scope is strictly next-service demand forecasting and prep guidance under explicit "
        "unit economics; automated food-safety judgments are explicitly excluded (human manager sign-off required per NFR-01).",
        body,
    ))
    obj_rows = [
        ["ID", "Requirement", "Implemented Outcome"],
        ["FR-01", "Check prepared = sold + leftover", "626 PASS, 2 documented disposals, 2 discrepancies flagged in ledger"],
        ["FR-02", "Seasonal/rolling baseline & ML model", "SeasonalRollingBaseline vs CensorAwareRidge vs PoissonGLM"],
        ["FR-03", "Safe quantity rules & stock-out censoring", "EM truncated-normal uncensoring + Newsvendor Critical Ratio"],
        ["FR-04", "Simulate waste & lost-sales cost (3 policies)", "Naive Baseline vs Zero-Waste P25 vs Censor-Aware Newsvendor"],
        ["FR-05", "Per-item uncertainty & manager override", "Conformal 80% [P10, P90] intervals + live CLI/UI quantity overrides"],
        ["NFR-01..03", "Safety caps, declared costs, closures", "1-slot perishability zero-salvage, batch caps, Sep 21 closure override"],
    ]
    story.append(make_table(obj_rows, [2.2 * cm, 5.6 * cm, 9.2 * cm]))

    # 3. Literature & Sources
    story.append(Paragraph("3. Literature & Data Sources", h1))
    story.append(Paragraph(
        "1. Arrow, K. J., Harris, T., & Marschak, J. (1951). Optimal Inventory Policy (Newsvendor Critical Ratio formulation). Econometrica, 19(3), 250-272.<br/>"
        "2. Nahmias, S. (1994). Demand Estimation in Lost Sales Inventory Systems (Censoring bias & EM uncensoring). Naval Research Logistics, 41(6), 739-757.<br/>"
        "3. WRAP / UNEP Food Waste Index & Campus Dining Analytics (2024). Portion forecasting and perishable batch control best practices.<br/>"
        "4. Dataset Source & License Statement: Transparent synthetic 42-day service demand log paired with 2 days of observational spot counts "
        "(data/raw/observed_spot_counts.csv) under CC-BY-4.0 educational license; no personal or student PII is stored.",
        body,
    ))

    # 4. Data & EDA
    story.append(PageBreak())
    story.append(Paragraph("4. Data & Exploratory Data Analysis", h1))
    story.append(Paragraph(
        f"Dataset spans {cleaning_summary['date_range'][0]} to {cleaning_summary['date_range'][1]} ({cleaning_summary['unique_dates']} days, "
        f"{cleaning_summary['total_rows']} rows across 6 items and 3 meal slots). Raw CSVs in data/raw/ remain immutable. "
        f"Schema cleaning standardized {cleaning_summary['cleaning_events'][0]['rows_affected']} meal_slot case/whitespace issues, "
        f"1 price_band case entry, and imputed 2 missing weather/temp_c entries using same-day median/mode (zero target leakage). "
        f"Overall stock-out censoring affects {cleaning_summary['censoring_rate_overall']*100:.1f}% of active services ({cleaning_summary['total_censored_rows']} rows), "
        "reaching 54.9% on Chicken Biryani (ITEM-04) and 50.4% on Masala Dosa (ITEM-03). "
        "Surprising Demand Day (Section 08): On 2026-09-25, an unscheduled heavy storm and workshop overflow drove Coffee & Dosa dinner demand +80% above normal while chilled Curd Rice fell ~42%.",
        body,
    ))
    story.append(RLImage(str(fig1), width=17.0 * cm, height=9.8 * cm))
    story.append(Spacer(1, 6))

    # 5. Design & Methods
    story.append(Paragraph("5. Design & Methods", h1))
    story.append(Paragraph(
        "Architecture: Immutable Raw Layer -> Cleaning & FR-01 Reconciliation Pipeline -> Causal Lag Feature Engineering (shift(1), zero future leakage) "
        "-> Train-Only Preprocessing Fit (StandardScaler + One-Hot item_slot/day_type) -> Model Training (Baseline vs EM Censor-Aware Ridge vs Poisson GLM) "
        "-> Validation Conformal Uncertainty Calibration -> Newsvendor Optimizer (NFR-01 bounded) -> Flask Dashboard & CLI.",
        body,
    ))
    story.append(Paragraph(
        "Chronological Split (T4): Weeks 1-4 (28 days, 420 rows) Train; Week 5 (7 days, 105 rows) Validation; Week 6 (7 days, 105 rows) Holdout Test. "
        "Because stock-outs censor observed sales at units_prepared, naive regression systematically under-forecasts popular items. We apply 4 iterations "
        "of truncated-normal EM uncensoring on training stock-outs before fitting Ridge and Poisson GLM.",
        body,
    ))

    # 6. Results & Experiments
    story.append(PageBreak())
    story.append(Paragraph("6. Results, Model Comparison & Acceptance Tests", h1))
    m_test = model_meta["metrics_summary"]["test"]
    res_rows = [
        ["Model", "Uncens. MAE", "Latent MAE", "Latent RMSE", "Censored Subset MAE"],
        ["SeasonalRollingBaseline", m_test["baseline"]["uncensored_mae"], m_test["baseline"]["latent_demand_mae"], m_test["baseline"]["latent_demand_rmse"], m_test["baseline"]["censored_subset_mae"]],
        ["CensorAwareRidge (EM)", m_test["censor_aware_ridge"]["uncensored_mae"], m_test["censor_aware_ridge"]["latent_demand_mae"], m_test["censor_aware_ridge"]["latent_demand_rmse"], m_test["censor_aware_ridge"]["censored_subset_mae"]],
        ["CensorAwarePoissonGLM", m_test["poisson_glm"]["uncensored_mae"], m_test["poisson_glm"]["latent_demand_mae"], m_test["poisson_glm"]["latent_demand_rmse"], m_test["poisson_glm"]["censored_subset_mae"]],
    ]
    story.append(make_table(res_rows, [4.6 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm, 4.0 * cm]))
    story.append(Spacer(1, 6))
    story.append(RLImage(str(fig2), width=17.0 * cm, height=9.5 * cm))
    story.append(Spacer(1, 6))

    # 3 Error Examples
    merged_err = holdout_df.merge(
        audit_df,
        left_on=["service_date_str", "meal_slot", "item_id"],
        right_on=["service_date", "meal_slot", "item_id"],
        how="left",
    )
    merged_err["abs_err"] = (merged_err["latent_unconstrained_demand"] - merged_err["pred_p50"]).abs()
    top3 = merged_err.sort_values("abs_err", ascending=False).head(3)
    err_rows = [["Date", "Slot", "Item", "True Demand", "Pred P50", "Abs Err", "Likely Cause"]]
    for _, r in top3.iterrows():
        cause = "Campus Fest surge + censored lag" if r["event_flag"] else ("Exam peak variance" if r["exam_flag"] else "Daily Poisson noise")
        err_rows.append([r["service_date_str"], r["meal_slot"], r["item_name"], int(r["latent_unconstrained_demand"]), round(float(r["pred_p50"]), 1), round(float(r["abs_err"]), 1), cause])
    story.append(Paragraph("Top 3 Holdout Error Examples:", h2))
    story.append(make_table(err_rows, [2.2 * cm, 1.8 * cm, 3.2 * cm, 2.1 * cm, 2.0 * cm, 1.8 * cm, 3.9 * cm]))
    story.append(Spacer(1, 8))

    # Policy Simulation + Fig 3
    story.append(Paragraph("Three-Policy Cost Simulation (7-Day Holdout, INR):", h2))
    pol_rows = [["Policy", "Prepared", "Waste Cost", "Lost-Sales Cost", "Total Cost", "Fill Rate"]]
    for p in sim_report["policies"]:
        pol_rows.append([p["policy_name"], p["total_prepared_units"], f"Rs.{p['waste_cost_inr']:,.0f}", f"Rs.{p['lost_sales_cost_inr']:,.0f}", f"Rs.{p['total_mismatch_cost_inr']:,.0f}", f"{p['fill_rate_pct']}%"])
    story.append(make_table(pol_rows, [5.4 * cm, 2.0 * cm, 2.5 * cm, 2.8 * cm, 2.5 * cm, 1.8 * cm]))
    story.append(Spacer(1, 6))
    story.append(RLImage(str(fig3), width=17.0 * cm, height=9.5 * cm))

    # Acceptance test log table
    at_rows = [["Case", "Condition", "Observed Outcome", "Status"]]
    for a in acceptance_ev["acceptance_tests"]:
        if a["case"] == "AT-01":
            obs = f"Observed mean={a['mean_observed_sales']} vs EM uncensored={a['mean_em_uncensored_target']} (+{a['uplift_units']}u)"
        elif a["case"] == "AT-02":
            obs = f"Event=1 prep {a['prep_with_event_units']}u -> Cancelled prep {a['prep_cancelled_event_units']}u ({a['delta_units']}u)"
        else:
            obs = f"0.3x prep {a['low_penalty_prep_units']}u -> 2.5x prep {a['high_penalty_prep_units']}u (Waste Rs.{a['low_penalty_exp_waste_inr']}->Rs.{a['high_penalty_exp_waste_inr']})"
        at_rows.append([a["case"], a["condition"], obs, "PASS" if a["passed"] else "FAIL"])
    story.append(Spacer(1, 6))
    story.append(Paragraph("Acceptance Test Execution Evidence:", h2))
    story.append(make_table(at_rows, [1.6 * cm, 5.2 * cm, 8.6 * cm, 1.6 * cm]))

    # 7. Safety & Limitations
    story.append(PageBreak())
    story.append(Paragraph("7. Safety, Privacy & Limitations", h1))
    story.append(Paragraph(
        "• Food-Safety Boundary (NFR-01): The planner makes ZERO automated food-safety judgments. Single-service perishables (shelf_life_slots=1) "
        "carry zero salvage value and must be discarded after service. Prep quantities are hard-capped at max_batch_capacity.<br/>"
        "• Privacy: Only item-level aggregate meal counts are processed; zero student identities or transaction PII exist.<br/>"
        "• Data & Failure Modes: Unscheduled campus shocks (like Sep 25 storm + surprise workshop) cannot be anticipated by pre-service calendar flags "
        "and require real-time manager override (FR-05). Residual intervals assume stationarity across normal and exam weeks; sudden regime shifts "
        "can widen errors, motivating the live manager override and closure correction controls.",
        body,
    ))

    # 8. Conclusion & Appendix
    story.append(Paragraph("8. Conclusion & Appendix", h1))
    story.append(Paragraph(
        f"Combining EM uncensoring with Poisson GLM and Newsvendor critical-ratio optimization saves INR {sim_report['net_savings_vs_naive_baseline_inr']:,.0f} "
        f"({sim_report['net_savings_vs_naive_baseline_pct']}%) per week over naive rolling prep while improving fill rate from "
        f"{sim_report['policies'][0]['fill_rate_pct']}% to {sim_report['policies'][2]['fill_rate_pct']}%. "
        "Future enhancements include real-time POS hourly depletion curves for intraday batch cooking and multi-canteen transfer optimization.",
        body,
    ))
    story.append(Paragraph(
        "Repository Artifacts: README.md, requirements.txt, environment.yml, data/source_manifest.json, "
        "reports/reconciled_item_ledger.csv, reports/policy_comparison_table.csv, reports/acceptance_test_evidence.json, "
        "docs/T1_use_case_and_traceability.md, docs/experiment_journal.md, docs/cost_assumption_sheet.md, docs/demo_script_3_5min.md.",
        body,
    ))

    doc.build(story)


def generate_all_reports() -> Dict[str, str]:
    """Generate all charts, results tables, acceptance evidence, and final_report.pdf."""
    variant = load_team_variant()
    cleaned_df, cleaning_summary = clean_and_reconcile(save_outputs=False)
    reports_dir = PROJECT_ROOT / "reports"
    figs_dir = reports_dir / "figures"

    model_meta = json.loads((PROJECT_ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    sim_report = json.loads((reports_dir / "policy_simulation_summary.json").read_text(encoding="utf-8"))
    holdout_df = pd.read_csv(reports_dir / "holdout_test_predictions.csv")
    audit_df = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "synthetic_ground_truth_audit.csv")

    fig1 = figs_dir / "fig1_demand_and_censoring_eda.png"
    fig2 = figs_dir / "fig2_model_comparison_and_intervals.png"
    fig3 = figs_dir / "fig3_three_policy_cost_tradeoff.png"

    generate_eda_chart(cleaned_df, fig1)
    generate_model_comparison_chart(model_meta["metrics_summary"], holdout_df, audit_df, fig2)
    generate_policy_tradeoff_chart(sim_report, holdout_df, audit_df, fig3)
    acceptance_ev = generate_acceptance_evidence()

    # Results summary table CSV (SRS Section 13)
    rows = []
    for split_name in ("validation", "test"):
        for model_name, m in model_meta["metrics_summary"][split_name].items():
            rows.append({"split": split_name, "model": model_name, **m})
    pd.DataFrame(rows).to_csv(reports_dir / "results_summary_table.csv", index=False)

    out_pdf = reports_dir / "final_report.pdf"
    build_final_pdf_report(
        variant=variant,
        cleaning_summary=cleaning_summary,
        model_meta=model_meta,
        sim_report=sim_report,
        acceptance_ev=acceptance_ev,
        holdout_df=holdout_df,
        audit_df=audit_df,
        fig1=fig1,
        fig2=fig2,
        fig3=fig3,
        out_pdf=out_pdf,
    )
    return {
        "fig1": str(fig1),
        "fig2": str(fig2),
        "fig3": str(fig3),
        "final_report_pdf": str(out_pdf),
    }


if __name__ == "__main__":
    print(json.dumps(generate_all_reports(), indent=2))
