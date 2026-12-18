"""PriceModel: feature step + LightGBM + CatBoost blend trained on log(price).

Everything needed at inference (feature code, category levels, models, interval
widths) lives in this one object, so the app cannot drift from training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

from .features import CATEGORICAL, FEATURES, CarFeatures


class PriceModel:
    def __init__(self, lgbm_params: dict, cat_params: dict, weights=(0.5, 0.5), random_state: int = 42):
        self.lgbm_params = dict(lgbm_params)
        self.cat_params = dict(cat_params)
        self.weights = weights
        self.random_state = random_state
        self.features = CarFeatures()
        self.categories_: dict[str, list] = {}
        self.lgbm_: LGBMRegressor | None = None
        self.cat_: CatBoostRegressor | None = None
        self.interval_: tuple[float, float] = (0.0, 0.0)  # log-residual quantiles
        self.interval_coverage_: float | None = None

    # ---- helpers -------------------------------------------------------
    def _lgbm_frame(self, F: pd.DataFrame) -> pd.DataFrame:
        F = F.copy()
        for c in CATEGORICAL:
            F[c] = pd.Categorical(F[c], categories=self.categories_[c])
        return F

    # ---- API -----------------------------------------------------------
    def fit(self, X: pd.DataFrame, y: pd.Series, eval_set: tuple | None = None,
            lgbm_iters: int | None = None, cat_iters: int | None = None) -> "PriceModel":
        F = self.features.transform(X)
        ylog = np.log(np.asarray(y, dtype=float))
        self.categories_ = {c: sorted(F[c].unique().tolist()) for c in CATEGORICAL}

        lp = {**self.lgbm_params, "random_state": self.random_state, "verbose": -1, "n_jobs": 2}
        cp = {**self.cat_params, "random_seed": self.random_state, "verbose": 0, "thread_count": 2,
              "allow_writing_files": False}
        if lgbm_iters:
            lp["n_estimators"] = lgbm_iters
        if cat_iters:
            cp["iterations"] = cat_iters

        self.lgbm_ = LGBMRegressor(**lp)
        self.cat_ = CatBoostRegressor(**cp, cat_features=CATEGORICAL)

        if eval_set is not None:  # early stopping on a validation fold
            Fv = self.features.transform(eval_set[0])
            yv = np.log(np.asarray(eval_set[1], dtype=float))
            from lightgbm import early_stopping
            self.lgbm_.fit(self._lgbm_frame(F), ylog, eval_X=self._lgbm_frame(Fv), eval_y=yv,
                           callbacks=[early_stopping(200, verbose=False)])
            self.cat_.fit(F, ylog, eval_set=(Fv, yv), early_stopping_rounds=200)
        else:
            self.lgbm_.fit(self._lgbm_frame(F), ylog)
            self.cat_.fit(F, ylog)
        return self

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        F = self.features.transform(X)
        p1 = self.lgbm_.predict(self._lgbm_frame(F))
        p2 = self.cat_.predict(F)
        return self.weights[0] * p1 + self.weights[1] * p2

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(X))

    def predict_interval(self, X: pd.DataFrame) -> pd.DataFrame:
        lp = self.predict_log(X)
        lo, hi = self.interval_
        return pd.DataFrame({"price": np.exp(lp), "low": np.exp(lp + lo), "high": np.exp(lp + hi)})

    def calibrate_interval(self, oof_log_residuals: np.ndarray, coverage: float = 0.8):
        """Split-conformal style range from out-of-fold residuals (y - pred, in log space)."""
        a = (1 - coverage) / 2
        self.interval_ = (float(np.quantile(oof_log_residuals, a)), float(np.quantile(oof_log_residuals, 1 - a)))
        self.interval_coverage_ = coverage
        return self

    @property
    def best_iterations(self) -> tuple[int, int]:
        return int(self.lgbm_.best_iteration_ or self.lgbm_.n_estimators), int(self.cat_.get_best_iteration() or 0) + 1
