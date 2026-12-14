"""Flask Manager Dashboard & Decision Analytics API (T6, FR-04, FR-05, NFR-01..03)."""

from __future__ import annotations

import json
import os
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from .cli import build_next_service_frame
from .config_loader import (
    PROJECT_ROOT,
    load_closure_overrides,
    load_team_variant,
    save_closure_overrides,
)
from .data_pipeline import clean_and_reconcile
from .modeling import MODEL_VERSION, compute_lag_features, load_saved_bundle
from .policy_simulator import recommend_prep_quantities, simulate_three_policies

TEMPLATE_DIR = PROJECT_ROOT / "src" / "canteen_planner" / "templates"
STATIC_DIR = PROJECT_ROOT / "src" / "canteen_planner" / "static"

# Pre-hashed demo accounts for Manager & Mentor evaluation roles
USERS: Dict[str, Dict[str, str]] = {
    "manager": {
        "display_name": "Canteen Kitchen Manager",
        "role": "manager",
        "password_hash": generate_password_hash("canteen-mgr"),
    },
    "mentor": {
        "display_name": "Mentor / Evaluator",
        "role": "mentor",
        "password_hash": generate_password_hash("canteen-mentor"),
    },
}


def create_app() -> Flask:
    app = Flask(__name__, template_folder=str(TEMPLATE_DIR), static_folder=str(STATIC_DIR))
    app.secret_key = os.environ.get("CANTEEN_SECRET_KEY", "ml05-smart-canteen-dev-secret")

    def login_required(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if "user" not in session:
                if request.path.startswith("/api/"):
                    return jsonify({"error": "Authentication required. Please sign in at /login."}), 401
                return redirect(url_for("login"))
            return fn(*args, **kwargs)

        return wrapper

    @app.route("/login", methods=["GET", "POST"])
    def login() -> Any:
        variant = load_team_variant()
        if "user" in session and request.method == "GET":
            return redirect(url_for("index"))

        error = None
        if request.method == "POST":
            username = (request.form.get("username") or "").strip().lower()
            password = request.form.get("password") or ""
            user_rec = USERS.get(username)
            if user_rec and check_password_hash(user_rec["password_hash"], password):
                session["user"] = {
                    "username": username,
                    "display_name": user_rec["display_name"],
                    "role": user_rec["role"],
                }
                return redirect(url_for("index"))
            error = "Invalid username or password."
            return render_template("login.html", variant=variant, model_version=MODEL_VERSION, error=error), 401

        return render_template("login.html", variant=variant, model_version=MODEL_VERSION, error=error)

    @app.route("/logout", methods=["GET", "POST"])
    def logout() -> Any:
        session.pop("user", None)
        return redirect(url_for("login"))

    @app.route("/")
    @login_required
    def index() -> str:
        variant = load_team_variant()
        return render_template(
            "dashboard.html",
            variant=variant,
            model_version=MODEL_VERSION,
            current_user=session["user"],
        )

    @app.route("/api/overview", methods=["GET"])
    @login_required
    def api_overview() -> Any:
        variant = load_team_variant()
        overrides = load_closure_overrides()
        reports_dir = PROJECT_ROOT / "reports"
        models_dir = PROJECT_ROOT / "models"

        cleaning_log = json.loads((reports_dir / "cleaning_and_reconciliation_log.json").read_text(encoding="utf-8"))
        model_meta = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
        policy_sim = json.loads((reports_dir / "policy_simulation_summary.json").read_text(encoding="utf-8"))
        spot_counts = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "observed_spot_counts.csv").to_dict(orient="records")

        return jsonify(
            {
                "variant": variant,
                "overrides": overrides,
                "cleaning_summary": cleaning_log,
                "model_metadata": model_meta,
                "policy_simulation": policy_sim,
                "spot_counts": spot_counts,
            }
        )

    @app.route("/api/forecast", methods=["POST"])
    @login_required
    def api_forecast() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            service_date = str(payload.get("service_date", "2026-10-13"))
            meal_slot = str(payload.get("meal_slot", "lunch")).lower()
            day_type = str(payload.get("day_type", "weekday")).lower()
            event_flag = int(payload.get("event_flag", 0))
            exam_flag = int(payload.get("exam_flag", 0))
            rain_flag = int(payload.get("rain_flag", 0))
            temp_c = float(payload.get("temp_c", 27.0))
            shortage_mult = float(payload.get("shortage_penalty_multiplier", 1.0))
            is_closure = bool(payload.get("is_closure", False))

            if shortage_mult < 0 or shortage_mult > 10:
                return jsonify({"error": "shortage_penalty_multiplier must be between 0 and 10."}), 400
            if event_flag not in (0, 1) or exam_flag not in (0, 1) or rain_flag not in (0, 1):
                return jsonify({"error": "Flags must be 0 or 1."}), 400

            raw_mgr = payload.get("manager_overrides") or {}
            mgr_ovr: Dict[str, int] = {}
            for k, v in raw_mgr.items():
                if v is not None and str(v).strip() != "":
                    iv = int(v)
                    if iv < 0:
                        return jsonify({"error": f"Manager override for {k} must be non-negative."}), 400
                    mgr_ovr[str(k)] = iv

            raw_shelf = payload.get("shelf_life_overrides") or {}
            shelf_ovr: Dict[str, int] = {str(k): max(1, int(v)) for k, v in raw_shelf.items() if v is not None}

            bundle = load_saved_bundle(MODEL_VERSION)
            frame = build_next_service_frame(
                service_date=service_date,
                meal_slot=meal_slot,
                day_type=day_type,
                event_flag=event_flag,
                exam_flag=exam_flag,
                rain_flag=rain_flag,
                temp_c=temp_c,
                is_closure=is_closure,
            )
            fc = bundle.predict_with_uncertainty(frame)
            fc["baseline_pred"] = np.round(bundle.baseline.predict(frame), 2)
            rec = recommend_prep_quantities(
                fc,
                shortage_penalty_multiplier=shortage_mult,
                shelf_life_overrides=shelf_ovr,
                manager_overrides=mgr_ovr,
            )

            totals = {
                "recommended_prep_units": int(rec["policy_newsvendor_qty"].sum()),
                "final_prep_units": int(rec["final_prep_qty"].sum()),
                "expected_waste_cost": round(float(rec["expected_waste_cost"].sum()), 2),
                "expected_shortage_cost": round(float(rec["expected_shortage_cost"].sum()), 2),
                "expected_total_cost": round(float(rec["expected_total_cost"].sum()), 2),
                "assumptions": {
                    "model_version": MODEL_VERSION,
                    "selected_model": bundle.selected_model_name,
                    "shortage_penalty_multiplier": shortage_mult,
                    "time_horizon": f"Single service ({service_date} {meal_slot})",
                    "food_safety_note": "NFR-01 enforced: No automated food-safety judgment; manager signs off on physical freshness.",
                },
            }

            return jsonify({"items": rec.to_dict(orient="records"), "totals": totals})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/simulate", methods=["POST"])
    @login_required
    def api_simulate() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            shortage_mult = float(payload.get("shortage_penalty_multiplier", 1.0))
            if shortage_mult < 0 or shortage_mult > 10:
                return jsonify({"error": "shortage_penalty_multiplier must be between 0 and 10."}), 400
            raw_shelf = payload.get("shelf_life_overrides") or {}
            shelf_ovr: Dict[str, int] = {str(k): max(1, int(v)) for k, v in raw_shelf.items() if v is not None}

            cleaned_df, _ = clean_and_reconcile(save_outputs=False)
            featured = compute_lag_features(cleaned_df)
            test_df = featured[featured["split"] == "test"].copy()
            bundle = load_saved_bundle(MODEL_VERSION)
            fc = bundle.predict_with_uncertainty(test_df)
            fc["baseline_pred"] = np.round(bundle.baseline.predict(test_df), 2)
            audit_path = PROJECT_ROOT / "data" / "raw" / "synthetic_ground_truth_audit.csv"
            audit_df = pd.read_csv(audit_path) if audit_path.exists() else None
            sim = simulate_three_policies(
                fc,
                audit_truth_df=audit_df,
                shortage_penalty_multiplier=shortage_mult,
                shelf_life_overrides=shelf_ovr,
            )
            return jsonify({k: v for k, v in sim.items() if k != "per_item_recommendations"})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/closure", methods=["POST"])
    @login_required
    def api_closure() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            service_date = str(payload.get("service_date", "")).strip()
            if not service_date:
                return jsonify({"error": "service_date is required (YYYY-MM-DD)."}), 400
            pd.to_datetime(service_date, format="%Y-%m-%d", errors="raise")
            slot = str(payload.get("meal_slot", "ALL")).strip()
            reason = str(payload.get("reason", "Manual manager closure override")).strip()
            ovr = load_closure_overrides()
            ovr.setdefault("closure_days", []).append(
                {
                    "service_date": service_date,
                    "meal_slot": slot,
                    "reason": reason,
                    "exclude_from_training": True,
                    "approved_by": "Dashboard Manager",
                }
            )
            save_closure_overrides(ovr)
            return jsonify({"status": "saved", "closure_days": ovr["closure_days"]})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/ledger", methods=["GET"])
    @login_required
    def api_ledger() -> Any:
        ledger_path = PROJECT_ROOT / "reports" / "reconciled_item_ledger.csv"
        df = pd.read_csv(ledger_path)
        status_filter = request.args.get("status", "").strip().upper()
        if status_filter:
            df = df[df["reconciliation_status"] == status_filter]
        limit = min(200, int(request.args.get("limit", 50)))
        return jsonify({"rows": df.tail(limit).to_dict(orient="records"), "total_matching": int(len(df))})

    return app


def run_server(host: str | None = None, port: int | None = None, debug: bool = False) -> None:
    app = create_app()
    resolved_port = port if port is not None else int(os.environ.get("PORT", "5050"))
    resolved_host = host if host is not None else ("0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    app.run(host=resolved_host, port=resolved_port, debug=debug)


if __name__ == "__main__":
    run_server()
