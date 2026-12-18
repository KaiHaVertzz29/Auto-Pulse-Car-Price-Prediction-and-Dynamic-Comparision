"""Lookup tables the app needs to build sensible form defaults."""
from __future__ import annotations

import pandas as pd


def _mode(s: pd.Series):
    m = s.mode()
    return m.iloc[0] if len(m) else None


def build_ui_metadata(df: pd.DataFrame) -> dict:
    meta: dict = {"options": {}, "models": {}}
    for c in ["origin", "condition", "car_model", "exterior_color", "interior_color",
              "transmission", "drive_type", "engine_type"]:
        meta["options"][c] = sorted(df[c].dropna().unique().tolist())
    meta["year_range"] = [int(df.year_of_manufacture.min()), int(df.year_of_manufacture.max())]

    for (brand, grade), g in df.groupby(["brand", "grade"]):
        variants = g["variant"].value_counts()
        meta["models"].setdefault(brand, {})[grade] = {
            "n": int(len(g)),
            "car_types": g["car_model"].value_counts().index.tolist(),
            "variants": variants.index.tolist()[:60],
            "defaults": {
                "origin": _mode(g.origin),
                "transmission": _mode(g.transmission),
                "drive_type": _mode(g.drive_type),
                "engine_type": _mode(g.engine_type),
                "engine_capacity": round(float(g.engine_capacity.median()), 1),
                "seating_capacity": int(_mode(g.seating_capacity)),
                "num_of_doors": int(_mode(g.num_of_doors)),
                "exterior_color": _mode(g.exterior_color),
                "interior_color": _mode(g.interior_color),
            },
            "variant_defaults": {
                v: {"engine_capacity": round(float(vg.engine_capacity.median()), 1),
                    "transmission": _mode(vg.transmission),
                    "drive_type": _mode(vg.drive_type),
                    "engine_type": _mode(vg.engine_type),
                    "car_model": _mode(vg.car_model)}
                for v, vg in g.groupby("variant") if v in set(variants.index[:60])
            },
        }
    return meta
