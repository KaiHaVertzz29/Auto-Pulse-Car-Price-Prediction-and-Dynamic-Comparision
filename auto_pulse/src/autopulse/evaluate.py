"""Metrics and the reproduction of the original notebook model (baseline)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from .features import REFERENCE_YEAR


def regression_report(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    ape = np.abs(y_pred - y_true) / y_true
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "r2_log": float(r2_score(np.log(y_true), np.log(np.clip(y_pred, 1, None)))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape": float(ape.mean()),
        "median_ape": float(np.median(ape)),
        "within_10pct": float((ape <= 0.10).mean()),
        "within_20pct": float((ape <= 0.20).mean()),
        "n": int(len(y_true)),
    }


# ---------------------------------------------------------------------------
# Baseline = original notebook model: default RandomForest on raw dollars with
# one-hot features + the pre-computed brand_code column.
# ---------------------------------------------------------------------------
BASELINE_CAT = ["origin", "condition", "car_model", "exterior_color", "interior_color",
                "transmission", "drive_type", "engine_type", "brand_grade"]
BASELINE_NUM = ["mileage", "seating_capacity", "engine_capacity", "age", "brand_code"]


def baseline_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["brand_grade"] = out["brand"].astype(str) + "_" + out["grade"].astype(str)
    out["age"] = REFERENCE_YEAR - out["year_of_manufacture"]
    out["mileage"] = out["mileage"].fillna(0)
    return out[BASELINE_CAT + BASELINE_NUM]


def make_baseline(random_state: int = 73) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), BASELINE_CAT),
        ("mileage", MinMaxScaler(), ["mileage"]),
        ("num", "passthrough", [c for c in BASELINE_NUM if c != "mileage"]),
    ])
    return Pipeline([("pre", pre), ("rf", RandomForestRegressor(random_state=random_state, n_jobs=2))])
