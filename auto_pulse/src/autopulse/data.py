"""Data loading and cleaning.

The input is the cleaned listing table produced by the original notebook
(car_data.csv). This module adds the cleaning steps the notebook was missing:
removing re-posted duplicate listings, invalid mileage and invalid prices.
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

from . import load_config, resolve

log = logging.getLogger(__name__)

TARGET = "price_dollars"

RAW_COLUMNS = [
    "origin", "condition", "car_model", "mileage", "exterior_color", "interior_color",
    "num_of_doors", "seating_capacity", "transmission", "drive_type", "engine_type",
    "engine_capacity", "brand", "grade", "year_of_manufacture", "car_name",
]


def load_raw(cfg: dict | None = None) -> pd.DataFrame:
    """Load car_data.csv locally, downloading it once if missing."""
    cfg = cfg or load_config()
    path = resolve(cfg["data"]["local_path"])
    if not path.exists():
        log.info("Downloading dataset from %s", cfg["data"]["url"])
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(cfg["data"]["url"]).to_csv(path, index=False)
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def extract_variant(car_name: str, brand: str, grade: str) -> str:
    """Trim / variant text left in the listing title after removing brand, model and year.

    'Ford Ranger Wildtrak 3.2L 4x4 AT 2017' -> 'Wildtrak 3.2L 4x4 AT'
    """
    s = str(car_name)
    s = re.sub(r"\b(19|20)\d{2}\b", " ", s)
    s = re.sub(r"\bcar\b", " ", s, flags=re.I)
    s = s.replace(str(brand), " ", 1)
    if grade and grade != "other":
        s = re.sub(re.escape(str(grade)), " ", s, count=1, flags=re.I)
    s = " ".join(s.split())
    return s if s else "base"


def clean(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    dcfg = cfg["data"]
    n0 = len(df)
    df = df.copy()

    # normalise a few categorical spellings
    df["drive_type"] = df["drive_type"].replace({"4WD or AWD": "AWD - 4-wheel drive (AWD)"})
    df["interior_color"] = df["interior_color"].replace({"gray": "Grey"})
    df["exterior_color"] = df["exterior_color"].replace({"Take note": "Other"})

    # mileage: values above the limit are data-entry errors (e.g. 4,294,967,295 km)
    bad_mileage = df["mileage"] > dcfg["max_valid_mileage_km"]
    df.loc[bad_mileage, "mileage"] = np.nan
    # new cars always have 0 km
    df.loc[df["condition"] == "New car", "mileage"] = 0

    df = df[df[TARGET] >= dcfg["min_price_usd"]]

    df["variant"] = [extract_variant(n, b, g) for n, b, g in zip(df.car_name, df.brand, df.grade)]

    # the same car re-posted several times -> identical rows. Keeping them lets
    # copies land in both train and test and inflates the score.
    df = df.drop_duplicates(subset=RAW_COLUMNS + [TARGET]).reset_index(drop=True)

    log.info("clean: %d -> %d rows (%d invalid mileage set to NaN)", n0, len(df), int(bad_mileage.sum()))
    return df
