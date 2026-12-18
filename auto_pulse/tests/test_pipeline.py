import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autopulse import load_config, resolve  # noqa: E402
from autopulse.data import extract_variant  # noqa: E402
from autopulse.evaluate import regression_report  # noqa: E402
from autopulse.features import FEATURES, CarFeatures  # noqa: E402


def test_extract_variant():
    assert extract_variant("Ford Ranger Wildtrak 3.2L 4x4 AT 2017", "Ford", "Ranger") == "Wildtrak 3.2L 4x4 AT"
    assert extract_variant("Toyota Camry 2023 car", "Toyota", "Camry") == "base"


def test_features_handle_missing_columns():
    X = pd.DataFrame([{"brand": "Toyota", "grade": "Vios", "year_of_manufacture": 2019,
                       "condition": "Used car", "mileage": None}])
    F = CarFeatures().transform(X)
    assert list(F.columns) == FEATURES
    assert F.loc[0, "age"] == 4
    assert F.loc[0, "brand_grade"] == "Toyota_Vios"


def test_metrics():
    r = regression_report([100, 200], [110, 180])
    assert r["mape"] == pytest.approx(0.10)
    assert r["within_10pct"] == 1.0


model_path = resolve(load_config()["artifacts"]["model_path"])


@pytest.mark.skipif(not model_path.exists(), reason="model not trained yet")
def test_predictions_are_sane():
    from autopulse.predict import predict_price
    new = predict_price({"brand": "Toyota", "grade": "Camry", "year_of_manufacture": 2023, "condition": "New car"})
    old = predict_price({"brand": "Toyota", "grade": "Camry", "year_of_manufacture": 2012,
                         "condition": "Used car", "mileage": 150000})
    assert 10_000 < old["price"] < new["price"] < 120_000
    assert new["low"] < new["price"] < new["high"]
    # unseen brand/model must not crash
    r = predict_price({"brand": "Nobrand", "grade": "X1", "year_of_manufacture": 2020, "condition": "Used car",
                       "mileage": 30000, "car_model": "SUV"})
    assert np.isfinite(r["price"])
