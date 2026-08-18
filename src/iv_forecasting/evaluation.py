from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def metrics(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def save_error_analysis(y_true, y_pred, dates, out_dir: str, feature_frame=None, model=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dates = pd.to_datetime(dates)
    residual = np.asarray(y_true) - np.asarray(y_pred)
    abs_error = np.abs(residual)

    plt.figure(figsize=(10, 5))
    plt.plot(dates, y_true, label="Actual")
    plt.plot(dates, y_pred, label="Predicted")
    plt.title("Actual vs Predicted Next-Day Implied Volatility")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "actual_vs_predicted.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(residual, bins=30)
    plt.axvline(0, linestyle="--")
    plt.title("Residual Distribution")
    plt.xlabel("Actual - Predicted")
    plt.tight_layout()
    plt.savefig(out / "residual_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(dates, residual)
    plt.axhline(0, linestyle="--")
    plt.title("Residuals Over Time")
    plt.tight_layout()
    plt.savefig(out / "residuals_over_time.png", dpi=160)
    plt.close()

    bins = pd.qcut(pd.Series(y_true), q=4, duplicates="drop")
    regime = pd.DataFrame({"regime": bins, "abs_error": abs_error}).groupby("regime", observed=True)["abs_error"].mean()
    plt.figure(figsize=(9, 4))
    regime.plot(kind="bar")
    plt.ylabel("Mean Absolute Error")
    plt.title("Error by Volatility Regime")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out / "error_by_volatility_regime.png", dpi=160)
    plt.close()

    if feature_frame is not None and model is not None:
        perm = permutation_importance(model, feature_frame, y_true, n_repeats=10, random_state=42, scoring="neg_mean_absolute_error")
        imp = pd.Series(perm.importances_mean, index=feature_frame.columns).sort_values(ascending=False).head(15)
        plt.figure(figsize=(9, 6))
        imp.sort_values().plot(kind="barh")
        plt.title("Top 15 Permutation Importances")
        plt.xlabel("Decrease in score (MAE-based)")
        plt.tight_layout()
        plt.savefig(out / "permutation_importance.png", dpi=160)
        plt.close()
        return imp.to_dict()
    return {}


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
