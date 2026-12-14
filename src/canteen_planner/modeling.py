"""Demand forecasting models, right-censoring reconstruction, and uncertainty estimation.

Implements:
- FR-02: Seasonal/rolling baseline and candidate ML models (Censor-Aware Ridge & Poisson GLM).
- FR-03 & AT-01: Iterative truncated-normal EM uncensoring so stock-out sales are never
  treated as unconstrained demand.
- FR-05: Per-item prediction uncertainty intervals (p10, p50, p90) via validation conformal quantiles.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from .config_loader import PROJECT_ROOT

MODEL_VERSION = "v1.0.0"

PRICE_BAND_MAP = {"low": 0.0, "medium": 1.0, "high": 2.0}


def compute_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal (lagged) demand & stock-out rate features per (item_id, meal_slot)."""
    out = df.sort_values(["item_id", "meal_slot", "service_date_dt"]).copy()

    # For lag features, mask closure days so an unusual closure doesn't distort next-day rolling mean
    out["_eff_sales_for_lag"] = np.where(out["is_closure_excluded"], np.nan, out["units_sold"].astype(float))
    # Also construct a basic censor-aware proxy for lag history (+15% when stocked out)
    out["_eff_uncensored_lag_src"] = np.where(
        out["is_closure_excluded"],
        np.nan,
        np.where(out["is_censored"], out["units_sold"] * 1.15, out["units_sold"].astype(float)),
    )
    out["_eff_censor_flag"] = np.where(out["is_closure_excluded"], np.nan, out["is_censored"].astype(float))

    grp = out.groupby(["item_id", "meal_slot"], group_keys=False)
    out["lag_1_sales"] = grp["_eff_uncensored_lag_src"].transform(lambda s: s.ffill().shift(1))
    out["rolling_7d_mean"] = grp["_eff_uncensored_lag_src"].transform(
        lambda s: s.shift(1).rolling(window=7, min_periods=1).mean()
    )
    out["rolling_7d_censor_rate"] = grp["_eff_censor_flag"].transform(
        lambda s: s.shift(1).rolling(window=7, min_periods=1).mean()
    )

    out = out.drop(columns=["_eff_sales_for_lag", "_eff_uncensored_lag_src", "_eff_censor_flag"])
    out = out.sort_values(["service_date_dt", "meal_slot", "item_id"]).reset_index(drop=True)
    return out


class FeaturePreprocessor:
    """Leakage-free feature preprocessor fit strictly on the training split."""

    NUMERIC_COLS = [
        "price_band_ord",
        "event_flag",
        "exam_flag",
        "rain_flag",
        "temp_c",
        "dow_sin",
        "dow_cos",
        "lag_1_sales",
        "rolling_7d_mean",
        "rolling_7d_censor_rate",
    ]
    CATEGORICAL_COLS = ["item_slot_key", "item_id", "meal_slot", "day_type"]

    def __init__(self) -> None:
        self.item_slot_means_: Dict[Tuple[str, str], float] = {}
        self.global_mean_: float = 80.0
        self.temp_median_: float = 26.0
        self.num_means_: np.ndarray | None = None
        self.num_stds_: np.ndarray | None = None
        self.categories_: Dict[str, List[str]] = {}
        self.feature_names_: List[str] = []

    def fit(self, train_df: pd.DataFrame) -> "FeaturePreprocessor":
        active = train_df[~train_df["is_closure_excluded"]]
        self.global_mean_ = float(active["units_sold"].mean()) if len(active) else 80.0
        self.temp_median_ = float(active["temp_c"].median()) if len(active) else 26.0
        self.item_slot_means_ = (
            active.groupby(["item_id", "meal_slot"])["units_sold"].mean().to_dict()
        )

        work = self._prepare_base_frame(train_df)
        num_mat = work[self.NUMERIC_COLS].to_numpy(dtype=float)
        self.num_means_ = num_mat.mean(axis=0)
        stds = num_mat.std(axis=0)
        self.num_stds_ = np.where(stds < 1e-6, 1.0, stds)

        self.categories_ = {
            col: sorted(work[col].astype(str).unique().tolist())
            for col in self.CATEGORICAL_COLS
        }

        self.feature_names_ = list(self.NUMERIC_COLS)
        for col in self.CATEGORICAL_COLS:
            for val in self.categories_[col]:
                self.feature_names_.append(f"{col}__{val}")
        return self

    def _prepare_base_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        work["item_slot_key"] = work["item_id"].astype(str) + "__" + work["meal_slot"].astype(str)
        work["price_band_ord"] = work["price_band"].map(lambda x: PRICE_BAND_MAP.get(str(x).lower(), 1.0))
        work["temp_c"] = work["temp_c"].fillna(self.temp_median_)

        def _fill_lag(row: pd.Series, col: str) -> float:
            val = row[col]
            if pd.notna(val):
                return float(val)
            return float(self.item_slot_means_.get((row["item_id"], row["meal_slot"]), self.global_mean_))

        work["lag_1_sales"] = [_fill_lag(r, "lag_1_sales") for _, r in work.iterrows()]
        work["rolling_7d_mean"] = [_fill_lag(r, "rolling_7d_mean") for _, r in work.iterrows()]
        work["rolling_7d_censor_rate"] = work["rolling_7d_censor_rate"].fillna(0.0)
        return work

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.num_means_ is None or self.num_stds_ is None:
            raise RuntimeError("FeaturePreprocessor must be fit before calling transform.")
        work = self._prepare_base_frame(df)
        num_mat = work[self.NUMERIC_COLS].to_numpy(dtype=float)
        num_scaled = (num_mat - self.num_means_) / self.num_stds_

        ohe_blocks = []
        for col in self.CATEGORICAL_COLS:
            cats = self.categories_[col]
            col_vals = work[col].astype(str).to_numpy()
            block = np.zeros((len(work), len(cats)), dtype=float)
            cat_to_idx = {c: i for i, c in enumerate(cats)}
            for r_i, v in enumerate(col_vals):
                if v in cat_to_idx:
                    block[r_i, cat_to_idx[v]] = 1.0
            ohe_blocks.append(block)

        return np.hstack([num_scaled] + ohe_blocks)


class SeasonalRollingBaseline:
    """FR-02 Baseline: Seasonal (item x slot x day_type) rolling mean on observed sales."""

    def __init__(self, window: int = 4) -> None:
        self.window = window
        self.group_means_: Dict[Tuple[str, str, str], float] = {}
        self.slot_means_: Dict[Tuple[str, str], float] = {}
        self.global_mean_: float = 80.0

    def fit(self, train_df: pd.DataFrame) -> "SeasonalRollingBaseline":
        active = train_df[~train_df["is_closure_excluded"]].sort_values("service_date_dt")
        self.global_mean_ = float(active["units_sold"].mean()) if len(active) else 80.0
        self.slot_means_ = active.groupby(["item_id", "meal_slot"])["units_sold"].mean().to_dict()

        for key, grp in active.groupby(["item_id", "meal_slot", "day_type"]):
            self.group_means_[key] = float(grp["units_sold"].tail(self.window).mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        preds = []
        for _, row in df.iterrows():
            k3 = (row["item_id"], row["meal_slot"], row["day_type"])
            k2 = (row["item_id"], row["meal_slot"])
            if k3 in self.group_means_:
                preds.append(self.group_means_[k3])
            elif k2 in self.slot_means_:
                preds.append(self.slot_means_[k2])
            else:
                preds.append(self.global_mean_)
        return np.asarray(preds, dtype=float)


class CensorAwareRidgeDemandModel:
    """FR-02 & FR-03 Candidate Model 1: Right-censoring EM + Ridge Regression."""

    def __init__(self, alpha: float = 2.0, em_iters: int = 4, max_censor_mult: float = 1.60) -> None:
        self.alpha = alpha
        self.em_iters = em_iters
        self.max_censor_mult = max_censor_mult
        self.preprocessor = FeaturePreprocessor()
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.item_slot_sigma_: Dict[Tuple[str, str], float] = {}
        self.global_sigma_: float = 12.0
        self.uncensored_train_targets_: np.ndarray | None = None

    def _fit_ridge(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
        n, p = X.shape
        X_aug = np.hstack([np.ones((n, 1)), X])
        reg = np.eye(p + 1) * self.alpha
        reg[0, 0] = 0.0  # do not regularize intercept
        theta = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y)
        return theta[1:], float(theta[0])

    def fit(self, train_df: pd.DataFrame) -> "CensorAwareRidgeDemandModel":
        active = train_df[~train_df["is_closure_excluded"]].reset_index(drop=True)
        self.preprocessor.fit(active)
        X = self.preprocessor.transform(active)

        y_obs = active["units_sold"].to_numpy(dtype=float)
        prepared = active["units_prepared"].to_numpy(dtype=float)
        censored_mask = active["is_censored"].to_numpy(dtype=bool)

        # Initial uncensoring step (AT-01: never assume observed sales == unconstrained demand on stock-outs)
        y_em = np.where(censored_mask, y_obs * 1.15 + 2.0, y_obs)

        for _ in range(self.em_iters):
            w, b = self._fit_ridge(X, y_em)
            mu = np.maximum(1.0, X @ w + b)

            # Estimate residual std per (item_id, meal_slot) on uncensored rows
            uncens_res = y_obs[~censored_mask] - mu[~censored_mask]
            self.global_sigma_ = float(max(4.0, np.std(uncens_res))) if len(uncens_res) > 3 else 12.0

            tmp = active.copy()
            tmp["_res"] = y_obs - mu
            self.item_slot_sigma_ = {}
            for key, grp in tmp[~tmp["is_censored"]].groupby(["item_id", "meal_slot"]):
                self.item_slot_sigma_[key] = float(max(4.0, grp["_res"].std(ddof=1))) if len(grp) >= 3 else self.global_sigma_

            # E-step: truncated normal conditional expectation E[D | D >= prepared]
            new_y = y_obs.copy()
            for idx in np.where(censored_mask)[0]:
                key = (active.loc[idx, "item_id"], active.loc[idx, "meal_slot"])
                sigma = self.item_slot_sigma_.get(key, self.global_sigma_)
                z = (prepared[idx] - mu[idx]) / sigma
                z_clip = float(np.clip(z, -4.0, 4.0))
                tail = max(1e-6, float(norm.sf(z_clip)))
                mills = float(norm.pdf(z_clip)) / tail
                cond_exp = mu[idx] + sigma * mills
                # Enforce physical floor > sold on stock-out and realistic upper cap
                new_y[idx] = float(np.clip(cond_exp, y_obs[idx] + 2.0, prepared[idx] * self.max_censor_mult))
            y_em = new_y

        self.weights_, self.bias_ = self._fit_ridge(X, y_em)
        self.uncensored_train_targets_ = y_em
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Model is not fitted.")
        X = self.preprocessor.transform(df)
        preds = np.maximum(1.0, X @ self.weights_ + self.bias_)
        # Respect explicit closure days when marked
        if "is_closure_excluded" in df.columns:
            preds = np.where(df["is_closure_excluded"].to_numpy(dtype=bool), 0.0, preds)
        return preds


class CensorAwarePoissonGLM:
    """FR-02 Candidate Model 2: L2-regularized Poisson GLM trained on EM-uncensored demand."""

    def __init__(self, l2_reg: float = 1.5) -> None:
        self.l2_reg = l2_reg
        self.preprocessor = FeaturePreprocessor()
        self.weights_: np.ndarray | None = None
        self.bias_: float = 4.0

    def fit(self, train_df: pd.DataFrame, uncensored_targets: np.ndarray) -> "CensorAwarePoissonGLM":
        active = train_df[~train_df["is_closure_excluded"]].reset_index(drop=True)
        self.preprocessor.fit(active)
        X = self.preprocessor.transform(active)
        y = np.maximum(1.0, uncensored_targets)

        n, p = X.shape
        init_theta = np.zeros(p + 1, dtype=float)
        init_theta[0] = float(np.log(max(1.0, y.mean())))

        def loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            b = theta[0]
            w = theta[1:]
            eta = np.clip(X @ w + b, -5.0, 8.0)
            lam = np.exp(eta)
            nll = float(np.mean(lam - y * eta) + 0.5 * self.l2_reg / n * np.sum(w ** 2))
            diff = (lam - y) / n
            grad_b = float(np.sum(diff))
            grad_w = X.T @ diff + (self.l2_reg / n) * w
            return nll, np.concatenate([[grad_b], grad_w])

        res = minimize(loss_and_grad, init_theta, jac=True, method="L-BFGS-B", options={"maxiter": 400})
        self.bias_ = float(res.x[0])
        self.weights_ = res.x[1:].copy()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Poisson GLM is not fitted.")
        X = self.preprocessor.transform(df)
        eta = np.clip(X @ self.weights_ + self.bias_, -5.0, 8.0)
        preds = np.exp(eta)
        if "is_closure_excluded" in df.columns:
            preds = np.where(df["is_closure_excluded"].to_numpy(dtype=bool), 0.0, preds)
        return preds


@dataclass
class TrainedForecasterBundle:
    """Serializable versioned bundle containing models, metrics, and per-item uncertainty."""

    version: str
    trained_at_utc: str
    selected_model_name: str
    baseline: SeasonalRollingBaseline
    ridge_model: CensorAwareRidgeDemandModel
    poisson_model: CensorAwarePoissonGLM
    item_slot_residual_quantiles: Dict[Tuple[str, str], Dict[str, float]] = field(default_factory=dict)
    global_residual_quantiles: Dict[str, float] = field(default_factory=dict)
    metrics_summary: Dict[str, Any] = field(default_factory=dict)
    feature_importance: List[Dict[str, Any]] = field(default_factory=list)

    def predict_with_uncertainty(
        self,
        df: pd.DataFrame,
        model_name: str | None = None,
    ) -> pd.DataFrame:
        """Predict point forecast and per-item 80% uncertainty interval (p10, p50, p90)."""
        chosen = model_name or self.selected_model_name
        if chosen == "baseline":
            p50 = self.baseline.predict(df)
        elif chosen == "poisson_glm":
            p50 = self.poisson_model.predict(df)
        else:
            p50 = self.ridge_model.predict(df)

        p10_list = []
        p90_list = []
        std_list = []
        for idx, (_, row) in enumerate(df.iterrows()):
            key = (row["item_id"], row["meal_slot"])
            q = self.item_slot_residual_quantiles.get(key, self.global_residual_quantiles)
            low = max(0.0, float(p50[idx] + q["q10"]))
            high = max(low + 1.0, float(p50[idx] + q["q90"]))
            if row.get("is_closure_excluded", False):
                low, high = 0.0, 0.0
            p10_list.append(round(low, 2))
            p90_list.append(round(high, 2))
            std_list.append(round(float(q["std"]), 2))

        out = df.copy()
        out["pred_p50"] = np.round(p50, 2)
        out["pred_p10"] = p10_list
        out["pred_p90"] = p90_list
        out["pred_std"] = std_list
        return out


def evaluate_predictions(
    df_eval: pd.DataFrame,
    preds: np.ndarray,
    audit_truth_df: pd.DataFrame | None = None,
) -> Dict[str, float]:
    """Compute MAE, RMSE, MAPE on uncensored actuals, plus audit latent-demand MAE if supplied."""
    active = df_eval[~df_eval["is_closure_excluded"]].copy()
    active_preds = preds[~df_eval["is_closure_excluded"].to_numpy(dtype=bool)]

    uncens_mask = ~active["is_censored"].to_numpy(dtype=bool)
    y_uncens = active.loc[uncens_mask, "units_sold"].to_numpy(dtype=float)
    p_uncens = active_preds[uncens_mask]

    mae_uncens = float(np.mean(np.abs(y_uncens - p_uncens)))
    rmse_uncens = float(np.sqrt(np.mean((y_uncens - p_uncens) ** 2)))
    mape_uncens = float(np.mean(np.abs(y_uncens - p_uncens) / np.maximum(1.0, y_uncens)) * 100.0)
    bias_uncens = float(np.mean(p_uncens - y_uncens))

    metrics: Dict[str, float] = {
        "uncensored_mae": round(mae_uncens, 3),
        "uncensored_rmse": round(rmse_uncens, 3),
        "uncensored_mape_pct": round(mape_uncens, 2),
        "uncensored_bias": round(bias_uncens, 3),
    }

    if audit_truth_df is not None:
        merged = active[["service_date_str", "meal_slot", "item_id"]].merge(
            audit_truth_df,
            left_on=["service_date_str", "meal_slot", "item_id"],
            right_on=["service_date", "meal_slot", "item_id"],
            how="left",
        )
        y_true_all = merged["latent_unconstrained_demand"].to_numpy(dtype=float)
        metrics["latent_demand_mae"] = round(float(np.mean(np.abs(y_true_all - active_preds))), 3)
        metrics["latent_demand_rmse"] = round(float(np.sqrt(np.mean((y_true_all - active_preds) ** 2))), 3)
        cens_mask = active["is_censored"].to_numpy(dtype=bool)
        if cens_mask.any():
            metrics["censored_subset_mae"] = round(
                float(np.mean(np.abs(y_true_all[cens_mask] - active_preds[cens_mask]))), 3
            )

    return metrics


def train_and_evaluate(
    cleaned_df: pd.DataFrame,
    audit_truth_df: pd.DataFrame | None = None,
    save_model: bool = True,
) -> Tuple[TrainedForecasterBundle, pd.DataFrame]:
    """Train baseline and candidate models on train split, calibrate uncertainty on val, evaluate on test."""
    featured = compute_lag_features(cleaned_df)

    train_df = featured[featured["split"] == "train"].copy()
    val_df = featured[featured["split"] == "val"].copy()
    test_df = featured[featured["split"] == "test"].copy()

    baseline = SeasonalRollingBaseline(window=4).fit(train_df)
    ridge = CensorAwareRidgeDemandModel(alpha=2.0, em_iters=4).fit(train_df)
    poisson = CensorAwarePoissonGLM(l2_reg=1.5).fit(train_df, ridge.uncensored_train_targets_)

    # Evaluate on validation split to select best model and calibrate conformal intervals
    val_preds = {
        "baseline": baseline.predict(val_df),
        "censor_aware_ridge": ridge.predict(val_df),
        "poisson_glm": poisson.predict(val_df),
    }
    val_metrics = {
        name: evaluate_predictions(val_df, preds, audit_truth_df)
        for name, preds in val_preds.items()
    }

    # Select best ML model on validation uncensored RMSE (tie-break to censor_aware_ridge)
    candidate_names = ["censor_aware_ridge", "poisson_glm"]
    selected_name = min(candidate_names, key=lambda m: val_metrics[m]["uncensored_rmse"])

    # Calibrate per-(item_id, meal_slot) residual quantiles on validation uncensored rows
    val_active = val_df[~val_df["is_closure_excluded"] & ~val_df["is_censored"]].copy()
    val_active["_pred"] = val_preds[selected_name][(~val_df["is_closure_excluded"] & ~val_df["is_censored"]).to_numpy()]
    val_active["_res"] = val_active["units_sold"] - val_active["_pred"]

    all_res = val_active["_res"].to_numpy(dtype=float)
    n_all = max(1, len(all_res))
    inflate_all = float(np.sqrt((n_all + 1.0) / n_all))
    std_all = float(max(5.0, np.std(all_res, ddof=1) * inflate_all))
    abs_q80_all = float(max(np.quantile(np.abs(all_res), 0.80) * inflate_all, 1.35 * std_all))
    global_q = {
        "q10": -abs_q80_all,
        "q90": abs_q80_all,
        "std": std_all,
    }

    item_slot_q: Dict[Tuple[str, str], Dict[str, float]] = {}
    for key, grp in val_active.groupby(["item_id", "meal_slot"]):
        r = grp["_res"].to_numpy(dtype=float)
        if len(r) >= 4:
            inf = float(np.sqrt((len(r) + 1.0) / len(r)))
            s_grp = float(max(5.0, np.std(r, ddof=1) * inf))
            abs_q80 = float(max(np.quantile(np.abs(r), 0.80) * inf, 1.35 * s_grp))
            item_slot_q[key] = {
                "q10": -abs_q80,
                "q90": abs_q80,
                "std": s_grp,
            }
        else:
            item_slot_q[key] = dict(global_q)

    # Evaluate all models on strict holdout test split
    test_preds = {
        "baseline": baseline.predict(test_df),
        "censor_aware_ridge": ridge.predict(test_df),
        "poisson_glm": poisson.predict(test_df),
    }
    test_metrics = {
        name: evaluate_predictions(test_df, preds, audit_truth_df)
        for name, preds in test_preds.items()
    }

    # Feature importances from standardized Ridge weights
    feat_imp = []
    if ridge.weights_ is not None:
        for fname, w in zip(ridge.preprocessor.feature_names_, ridge.weights_):
            feat_imp.append({"feature": fname, "weight": round(float(w), 4), "abs_weight": round(abs(float(w)), 4)})
        feat_imp.sort(key=lambda x: x["abs_weight"], reverse=True)

    bundle = TrainedForecasterBundle(
        version=MODEL_VERSION,
        trained_at_utc=datetime.now(timezone.utc).isoformat(),
        selected_model_name=selected_name,
        baseline=baseline,
        ridge_model=ridge,
        poisson_model=poisson,
        item_slot_residual_quantiles=item_slot_q,
        global_residual_quantiles=global_q,
        metrics_summary={
            "validation": val_metrics,
            "test": test_metrics,
            "selected_model": selected_name,
        },
        feature_importance=feat_imp,
    )

    test_with_ci = bundle.predict_with_uncertainty(test_df, model_name=selected_name)
    test_with_ci["baseline_pred"] = np.round(test_preds["baseline"], 2)
    test_with_ci["ridge_pred"] = np.round(test_preds["censor_aware_ridge"], 2)
    test_with_ci["poisson_pred"] = np.round(test_preds["poisson_glm"], 2)

    # Coverage check on uncensored test rows
    unc_test = test_with_ci[~test_with_ci["is_closure_excluded"] & ~test_with_ci["is_censored"]]
    if len(unc_test):
        cov = float(
            ((unc_test["units_sold"] >= unc_test["pred_p10"]) & (unc_test["units_sold"] <= unc_test["pred_p90"])).mean()
        )
        bundle.metrics_summary["test_interval_80_coverage"] = round(cov, 4)

    if save_model:
        models_dir = PROJECT_ROOT / "models"
        reports_dir = PROJECT_ROOT / "reports"
        models_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        model_path = models_dir / f"canteen_forecaster_{MODEL_VERSION}.pkl"
        with model_path.open("wb") as f:
            pickle.dump(bundle, f)

        meta = {
            "version": MODEL_VERSION,
            "trained_at_utc": bundle.trained_at_utc,
            "selected_model": selected_name,
            "metrics_summary": bundle.metrics_summary,
            "top_features": feat_imp[:12],
        }
        with (models_dir / "model_metadata.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        test_with_ci.to_csv(reports_dir / "holdout_test_predictions.csv", index=False)

    return bundle, test_with_ci


def load_saved_bundle(version: str = MODEL_VERSION) -> TrainedForecasterBundle:
    """Load saved versioned forecaster bundle."""
    path = PROJECT_ROOT / "models" / f"canteen_forecaster_{version}.pkl"
    with path.open("rb") as f:
        return pickle.load(f)
