"""Evaluation figures written to reports/figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NEW, OLD, INK, MUTED = "#2a6fdb", "#c9c9c9", "#222222", "#777777"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)


def make_figures(model, test_out: pd.DataFrame, out_dir: Path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y = test_out["price_dollars"].values

    # 1. predicted vs actual (log-log)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y, test_out.pred_new, s=4, alpha=0.35, color=NEW, linewidths=0)
    lims = [y.min() * 0.8, y.max() * 1.2]
    ax.plot(lims, lims, color=INK, lw=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Actual price (USD)"); ax.set_ylabel("Predicted price (USD)")
    ax.set_title("Held-out test set: predicted vs actual", loc="left", color=INK)
    _style(ax); fig.tight_layout(); fig.savefig(out_dir / "pred_vs_actual.png", dpi=130); plt.close(fig)

    # 2. median % error by price band, new vs baseline
    bands = pd.cut(y, [0, 15000, 30000, 60000, 100000, 200000, np.inf],
                   labels=["<15k", "15–30k", "30–60k", "60–100k", "100–200k", "200k+"])
    t = pd.DataFrame({"band": bands,
                      "new": np.abs(test_out.pred_new - y) / y,
                      "old": np.abs(test_out.pred_baseline - y) / y})
    g = t.groupby("band", observed=True)[["old", "new"]].median() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(g))
    ax.bar(x - 0.2, g.old, 0.4, color=OLD, label="Original model")
    ax.bar(x + 0.2, g.new, 0.4, color=NEW, label="New model")
    ax.set_xticks(x, g.index); ax.set_ylabel("Median absolute % error")
    ax.set_xlabel("Actual price band (USD)")
    ax.set_title("Median error by price band (test set)", loc="left", color=INK)
    ax.legend(frameon=False); _style(ax); fig.tight_layout()
    fig.savefig(out_dir / "error_by_price_band.png", dpi=130); plt.close(fig)

    # 3. LightGBM feature importance (gain)
    imp = pd.Series(model.lgbm_.booster_.feature_importance("gain"),
                    index=model.lgbm_.booster_.feature_name()).sort_values().tail(15)
    imp = imp / imp.sum() * 100
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(imp.index, imp.values, color=NEW)
    ax.set_xlabel("Share of total gain (%)")
    ax.set_title("Top features (LightGBM)", loc="left", color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(out_dir / "feature_importance.png", dpi=130); plt.close(fig)
    imp.sort_values(ascending=False).round(2).to_csv(out_dir.parent / "feature_importance.csv")
