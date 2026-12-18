"""Inference helpers used by the Streamlit app and the CLI.

    python -m autopulse.predict --brand Toyota --grade Camry --year 2019 \
        --condition "Used car" --mileage 45000
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache

import joblib
import pandas as pd

from . import load_config, resolve
from .features import INPUT_COLUMNS


@lru_cache(maxsize=1)
def load_artifacts():
    a = load_config()["artifacts"]
    model = joblib.load(resolve(a["model_path"]))
    with open(resolve(a["metadata_path"])) as f:
        meta = json.load(f)
    return model, meta


def complete_input(car: dict, meta: dict) -> dict:
    """Fill fields the user left out with the typical value for that brand/model/variant."""
    info = meta["models"].get(car["brand"], {}).get(car["grade"])
    row = dict(car)
    if info:
        defaults = dict(info["defaults"])
        defaults["car_model"] = info["car_types"][0]
        v = row.get("variant")
        if v and v in info.get("variant_defaults", {}):
            defaults.update({k: x for k, x in info["variant_defaults"][v].items() if x is not None})
        for k, val in defaults.items():
            if row.get(k) in (None, "", "Auto"):
                row[k] = val
    if row.get("condition") == "New car":
        row["mileage"] = 0
    row.setdefault("variant", "base")
    return row


def predict_price(car: dict) -> dict:
    model, meta = load_artifacts()
    row = complete_input(car, meta)
    X = pd.DataFrame([{c: row.get(c) for c in INPUT_COLUMNS}])
    out = model.predict_interval(X).iloc[0]
    return {"price": float(out.price), "low": float(out.low), "high": float(out.high), "input": row}


def predict_frame(df: pd.DataFrame) -> pd.DataFrame:
    model, _ = load_artifacts()
    return model.predict_interval(df)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--brand", required=True)
    p.add_argument("--grade", required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--condition", default="Used car")
    p.add_argument("--mileage", type=float, default=None)
    p.add_argument("--variant", default=None)
    a = p.parse_args()
    r = predict_price({"brand": a.brand, "grade": a.grade, "year_of_manufacture": a.year,
                       "condition": a.condition, "mileage": a.mileage, "variant": a.variant})
    print(f"${r['price']:,.0f}  (80% range ${r['low']:,.0f} – ${r['high']:,.0f})")


if __name__ == "__main__":
    main()
