"""End-to-end training: clean -> split -> CV -> fit -> evaluate -> save.

    python -m autopulse.train            # full run (CV + baseline comparison)
    python -m autopulse.train --fast     # skip CV of the baseline (quicker)
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

from . import load_config, resolve
from .data import TARGET, clean, load_raw
from .evaluate import baseline_frame, make_baseline, regression_report
from .features import REFERENCE_YEAR  # noqa: F401

ORIGINAL_AGE_YEAR = 2025  # age column in car_data.csv = 2025 - year
from .metadata import build_ui_metadata
from .model import PriceModel
from .report import make_figures

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
log = logging.getLogger("autopulse.train")


def _new_model(cfg) -> PriceModel:
    m = cfg["model"]
    return PriceModel(m["lightgbm"], m["catboost"], weights=tuple(m["blend_weights"]),
                      random_state=cfg["split"]["random_state"])


def _round(d: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def run(cfg: dict, cv_baseline: bool = True) -> dict:
    t0 = time.time()
    raw = load_raw(cfg)
    df = clean(raw, cfg)
    s = cfg["split"]
    train, test = train_test_split(df, test_size=s["test_size"], random_state=s["random_state"])
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    log.info("train=%d test=%d", len(train), len(test))

    # ---------------- cross-validation on the training set -----------------
    kf = KFold(s["cv_folds"], shuffle=True, random_state=s["random_state"])
    oof = np.zeros(len(train))
    oof_base = np.zeros(len(train))
    iters, fold_scores, fold_base = [], [], []
    for k, (tr_idx, va_idx) in enumerate(kf.split(train)):
        tr, va = train.iloc[tr_idx], train.iloc[va_idx]
        m = _new_model(cfg).fit(tr, tr[TARGET], eval_set=(va, va[TARGET]))
        oof[va_idx] = m.predict_log(va)
        iters.append(m.best_iterations)
        fold_scores.append(regression_report(va[TARGET], np.exp(oof[va_idx])))
        msg = f"fold {k}: new MAPE={fold_scores[-1]['mape']:.4f}"
        if cv_baseline:
            b = make_baseline().fit(baseline_frame(tr), tr[TARGET])
            oof_base[va_idx] = b.predict(baseline_frame(va))
            fold_base.append(regression_report(va[TARGET], oof_base[va_idx]))
            msg += f"  baseline MAPE={fold_base[-1]['mape']:.4f}"
        log.info(msg + f"  iters={iters[-1]}  ({time.time() - t0:.0f}s)")

    cv = {"new_model": _round(regression_report(train[TARGET], np.exp(oof))),
          "new_model_fold_std_mape": round(float(np.std([f["mape"] for f in fold_scores])), 4)}
    if cv_baseline:
        cv["baseline"] = _round(regression_report(train[TARGET], oof_base))
        cv["baseline_fold_std_mape"] = round(float(np.std([f["mape"] for f in fold_base])), 4)

    # ---------------- final fit on full training set ------------------------
    lgb_it = int(np.mean([i[0] for i in iters]) * 1.1)  # a bit more data -> a few more trees
    cat_it = int(np.mean([i[1] for i in iters]) * 1.1)
    model = _new_model(cfg).fit(train, train[TARGET], lgbm_iters=lgb_it, cat_iters=cat_it)
    model.calibrate_interval(np.log(train[TARGET].values) - oof, cfg["model"]["interval_coverage"])

    # ---------------- held-out test -----------------------------------------
    pred_test = model.predict_interval(test)
    test_rep = regression_report(test[TARGET], pred_test["price"])
    inside = (test[TARGET] >= pred_test["low"]) & (test[TARGET] <= pred_test["high"])
    test_rep["interval_coverage"] = float(inside.mean())

    base = make_baseline().fit(baseline_frame(train), train[TARGET])
    base_pred = base.predict(baseline_frame(test))
    base_rep = regression_report(test[TARGET], base_pred)

    # how the old app actually served the old model: age from datetime.now() while the
    # notebook trained with age relative to 2025, and engine_capacity = model mean - 0.5
    # (see original get_default_dataframe)
    served = test.copy()
    served["year_of_manufacture"] = served["year_of_manufacture"] - max(0, pd.Timestamp.now().year - ORIGINAL_AGE_YEAR)
    bg = train.groupby(["brand", "grade"]).engine_capacity.mean().rename("ec").reset_index()
    served = served.merge(bg, on=["brand", "grade"], how="left")
    served["engine_capacity"] = served["ec"].fillna(served["engine_capacity"]) - 0.5
    served_rep = regression_report(test[TARGET], base.predict(baseline_frame(served)))

    metrics = {
        "dataset": {"rows_raw": int(len(raw)), "rows_clean": int(len(df)),
                    "duplicates_removed": int(len(raw) - len(df)), "train": int(len(train)), "test": int(len(test))},
        "cv_5fold_train": cv,
        "test": {"new_model": _round(test_rep), "baseline_original_notebook": _round(base_rep),
                 "baseline_as_served_by_original_app": _round(served_rep)},
        "final_iterations": {"lightgbm": lgb_it, "catboost": cat_it},
        "interval": {"coverage_target": model.interval_coverage_,
                     "log_quantiles": [round(x, 4) for x in model.interval_]},
        "train_seconds": round(time.time() - t0, 1),
    }

    # ---------------- persist -----------------------------------------------
    a = cfg["artifacts"]
    resolve(a["model_path"]).parent.mkdir(parents=True, exist_ok=True)
    resolve(a["metrics_path"]).parent.mkdir(parents=True, exist_ok=True)
    meta = build_ui_metadata(df)
    meta["metrics"] = metrics
    joblib.dump(model, resolve(a["model_path"]), compress=3)
    with open(resolve(a["metadata_path"]), "w") as f:
        json.dump(meta, f)
    with open(resolve(a["metrics_path"]), "w") as f:
        json.dump(metrics, f, indent=2)
    test_out = test[["brand", "grade", "variant", "year_of_manufacture", "condition", TARGET]].copy()
    test_out["pred_new"] = pred_test["price"].values
    test_out["pred_baseline"] = base_pred
    test_out.to_csv(resolve("reports/test_predictions.csv"), index=False)
    make_figures(model, test_out, resolve(a["figures_dir"]))
    log.info("done in %.0fs", time.time() - t0)
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--fast", action="store_true", help="skip cross-validating the baseline")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    metrics = run(load_config(args.config), cv_baseline=not args.fast)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
