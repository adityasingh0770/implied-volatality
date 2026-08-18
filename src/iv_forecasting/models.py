from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class ModelResult:
    name: str
    model: object
    selected_features: List[str]
    validation_mae: float


def make_models() -> Dict[str, object]:
    return {
        "linear_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(n_estimators=400, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1)),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, max_leaf_nodes=15, l2_regularization=0.5, random_state=42)),
        ]),
    }


def select_features(X_train, y_train, feature_names, k=20):
    k = min(k, X_train.shape[1])
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("select", SelectKBest(mutual_info_regression, k=k)),
    ])
    pipe.fit(X_train, y_train)
    mask = pipe.named_steps["select"].get_support()
    return [f for f, keep in zip(feature_names, mask) if keep]
