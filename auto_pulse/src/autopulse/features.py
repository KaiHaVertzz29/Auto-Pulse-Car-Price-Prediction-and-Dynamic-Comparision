"""Feature engineering shared by training and inference (no train/serve skew)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Fixed reference year = year the listings were scraped. The original app used
# datetime.now().year, so every new year it silently aged every car by one more
# year compared with what the model was trained on.
REFERENCE_YEAR = 2023

CATEGORICAL = [
    "origin", "condition", "car_model", "exterior_color", "interior_color", "transmission",
    "drive_type", "engine_type", "brand", "brand_grade", "variant",
]
NUMERIC = [
    "year_of_manufacture", "age", "mileage", "log_mileage", "km_per_year", "engine_capacity",
    "seating_capacity", "num_of_doors", "is_4x4", "is_auto_in_name", "is_turbo",
    "is_premium_trim", "is_base_trim",
]
FEATURES = NUMERIC + CATEGORICAL

INPUT_COLUMNS = [
    "origin", "condition", "car_model", "mileage", "exterior_color", "interior_color",
    "num_of_doors", "seating_capacity", "transmission", "drive_type", "engine_type",
    "engine_capacity", "brand", "grade", "year_of_manufacture", "variant",
]

_PREMIUM = r"premium|luxury|limited|platinum|signature|titanium|wildtrak|amg|sport|prestige|exclusive|turbo|full|cao cấp|top"
_BASE = r"\bbase\b|standard|\bstd\b|\bmt\b|\be\b|deluxe"


class CarFeatures(BaseEstimator, TransformerMixin):
    """Turns a raw listing row into model features. Stateless."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for c in INPUT_COLUMNS:
            if c not in df:
                df[c] = np.nan
        df["variant"] = df["variant"].fillna("base").astype(str)
        df["brand_grade"] = df["brand"].astype(str) + "_" + df["grade"].astype(str)
        df["year_of_manufacture"] = pd.to_numeric(df["year_of_manufacture"], errors="coerce")
        df["age"] = (REFERENCE_YEAR - df["year_of_manufacture"]).clip(lower=0)
        df["mileage"] = pd.to_numeric(df["mileage"], errors="coerce")
        df["log_mileage"] = np.log1p(df["mileage"])
        df["km_per_year"] = df["mileage"] / (df["age"] + 1)
        v = df["variant"].str.lower()
        df["is_4x4"] = v.str.contains(r"4x4|4wd|awd|4matic|quattro|xdrive|htrac|4motion", regex=True).astype(int)
        df["is_auto_in_name"] = v.str.contains(r"\bat\b|cvt|dct|automatic", regex=True).astype(int)
        df["is_turbo"] = v.str.contains(r"turbo|\bt\b|tsi|tfsi|ecoboost|gdi", regex=True).astype(int)
        df["is_premium_trim"] = v.str.contains(_PREMIUM, regex=True).astype(int)
        df["is_base_trim"] = v.str.contains(_BASE, regex=True).astype(int)
        for c in CATEGORICAL:
            df[c] = df[c].astype(object).where(df[c].notna(), "missing").astype(str)
        for c in NUMERIC:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        return df[FEATURES]
