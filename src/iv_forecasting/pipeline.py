from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error

from .evaluation import metrics, save_error_analysis, save_json
from .models import make_models, select_features


def run_pipeline(input_path: str, target: str = "target_iv", output_dir: str = "outputs", model_dir: str = "models"):
    df = pd.read_csv(input_path, index_col=0, parse_dates=True)
    df = df.sort_index()
    feature_cols = [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])]
    X = df[feature_cols]
    y = df[target]

    n = len(df)
    train_end = int(n * 0.65)
    val_end = int(n * 0.82)
    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
    X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

    selected = select_features(X_train, y_train, feature_cols, k=min(20, len(feature_cols)))
    models = make_models()
    val_scores = {}
    fitted = {}
    for name, model in models.items():
        model.fit(X_train[selected], y_train)
        pred = model.predict(X_val[selected])
        val_scores[name] = mean_absolute_error(y_val, pred)
        fitted[name] = model

    # Persistence baseline.
    persistence_pred = df["VIX"].iloc[val_end:].values if "VIX" in df else None
    results = {"baseline_persistence": metrics(y_test, persistence_pred)} if persistence_pred is not None else {}

    best_name = min(val_scores, key=val_scores.get)
    best_model = fitted[best_name]
    test_pred = best_model.predict(X_test[selected])
    results[best_name] = metrics(y_test, test_pred)
    results["best_model"] = best_name
    results["validation_mae_by_model"] = val_scores
    # Reported for comparison only; model choice above uses validation MAE.
    results["test_metrics_by_model"] = {
        name: metrics(y_test, model.predict(X_test[selected])) for name, model in fitted.items()
    }
    results["train_rows"] = int(len(X_train))
    results["validation_rows"] = int(len(X_val))
    results["test_rows"] = int(len(X_test))
    results["feature_count"] = int(len(feature_cols))
    results["selected_feature_count"] = int(len(selected))
    results["selected_features"] = selected

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_json(results, out / "metrics.json")
    save_json(selected, out / "selected_features.json")
    importance = save_error_analysis(y_test, test_pred, X_test.index, out / "figures", X_test[selected], best_model)
    save_json(importance, out / "permutation_importance.json")

    Path(model_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "features": selected, "target": target}, Path(model_dir) / "best_model.joblib")
    pred_frame = pd.DataFrame({"actual": y_test.values, "predicted": test_pred}, index=X_test.index)
    pred_frame.to_csv(out / "test_predictions.csv")
    return results
