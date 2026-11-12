"""POST HOC (2026-11-12, after the results were seen): interval estimates for Model B vs Model A.

Specification: protocol.yaml, block post_hoc_2026_11_12.ci_b_minus_a. No existing result file is modified.

Statistic: relative change of Model B vs Model A in percent, 100 * (metric_B / metric_A - 1), for MAE, MASE
and RMSE of daily revenue over the 305 target days (negative = Model B more accurate).

Method: circular moving-block bootstrap of the target days. The errors of A and B and the MASE scale are
resampled jointly (paired), blocks keep the serial dependence of the losses. 95% percentile interval.
Block length: 7 days (h=1) and 14 days (h=7); doubled block lengths are reported as a sensitivity check.

Minimum detectable effect (design sensitivity, not observed power): with eps = bootstrap statistic minus
sample statistic, MDE = q_0.975(eps) + q_0.80(eps) is the true improvement that a two-sided 95% bootstrap
interval would detect with probability 0.80, assuming that the distribution of the estimation error does
not depend on the true effect (location shift). mde80_family3_pct uses q_(1 - 0.05/6) (first Holm step in a
family of 3 tests). Both are approximate and refer to the bootstrap interval, not to the DM-HLN test.

Variants: a_published (results/predictions.csv), b_closed_day_rule (results/predictions_closed_days.csv).
Output: results/ci_b_minus_a.csv

Run from repo root (after src/closed_days.py): .venv/Scripts/python.exe src/ci_b_minus_a.py
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CFG = yaml.safe_load((ROOT / "protocol.yaml").read_text(encoding="utf-8"))
SPEC = CFG["post_hoc_2026_11_12"]["ci_b_minus_a"]
TARGET = SPEC["target"]
METRICS = ["mae", "mase", "rmse"]


def circular_block_indices(n: int, block_length: int, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Index matrix (n_resamples x n): blocks of consecutive positions with random starts, wrapping at n."""
    k = math.ceil(n / block_length)
    starts = rng.integers(0, n, size=(n_resamples, k))
    idx = (starts[:, :, None] + np.arange(block_length)[None, None, :]) % n
    return idx.reshape(n_resamples, k * block_length)[:, :n]


def relative_changes(e_a: np.ndarray, e_b: np.ndarray, scale: np.ndarray, idx: np.ndarray | None = None) -> dict:
    """100 * (metric_B / metric_A - 1) for MAE, MASE, RMSE; on the sample (idx None) or per resample (rows)."""
    def take(x):
        return x if idx is None else x[idx]

    def mean(x):
        return take(x).mean(axis=-1)

    ae_a, ae_b = np.abs(e_a), np.abs(e_b)
    return {
        "mae": 100 * (mean(ae_b) / mean(ae_a) - 1),
        "mase": 100 * (mean(ae_b / scale) / mean(ae_a / scale) - 1),
        "rmse": 100 * (np.sqrt(mean(e_b ** 2)) / np.sqrt(mean(e_a ** 2)) - 1),
    }


def metric_levels(e: np.ndarray, scale: np.ndarray) -> dict:
    return {"mae": float(np.abs(e).mean()), "mase": float((np.abs(e) / scale).mean()),
            "rmse": float(np.sqrt((e ** 2).mean()))}


def bootstrap_summary(e_a: np.ndarray, e_b: np.ndarray, scale: np.ndarray, idx: np.ndarray,
                      level: float = 0.95) -> dict[str, dict]:
    """Point estimate, percentile interval, bootstrap SE and minimum detectable effects for each metric."""
    alpha = 1 - level
    point = relative_changes(e_a, e_b, scale)
    boot = relative_changes(e_a, e_b, scale, idx)
    out = {}
    for m in METRICS:
        eps = boot[m] - point[m]
        lo, hi = np.quantile(boot[m], [alpha / 2, 1 - alpha / 2])
        q80 = np.quantile(eps, 0.80)
        out[m] = {"change_pct": float(point[m]), "ci_lo_pct": float(lo), "ci_hi_pct": float(hi),
                  "boot_se_pct": float(boot[m].std(ddof=1)),
                  "mde80_pct": float(np.quantile(eps, 1 - alpha / 2) + q80),
                  "mde80_family3_pct": float(np.quantile(eps, 1 - alpha / 6) + q80)}
    return out


def load_predictions() -> pd.DataFrame:
    a = pd.read_csv(RES / "predictions.csv", parse_dates=["date"])
    a = a[a["target"] == TARGET].assign(variant="a_published")
    b = pd.read_csv(RES / "predictions_closed_days.csv", parse_dates=["date"])
    b = b[(b["target"] == TARGET) & (b["variant"] == "b_closed_day_rule")]
    cols = ["variant", "h", "model", "feature_set", "date", "y", "yhat", "scale"]
    p = pd.concat([a[cols], b[cols]], ignore_index=True)
    return p[p["h"].isin(SPEC["horizons"]) & p["model"].isin(SPEC["models"]) & p["feature_set"].isin(["A", "B"])]


def main() -> None:
    t0 = time.time()
    pred = load_predictions()
    seed, n_res, level = int(SPEC["seed"]), int(SPEC["n_resamples"]), float(SPEC["confidence_level"])
    blocks = [(role, {int(h): int(L) for h, L in d.items()}) for role, d in SPEC["block_length_days"].items()]
    rows = []
    for h in SPEC["horizons"]:
        for role, by_h in blocks:
            L = by_h[int(h)]
            n = pred[(pred["h"] == h)]["date"].nunique()
            idx = circular_block_indices(n, L, n_res, np.random.default_rng([seed, int(h), L]))
            for variant in SPEC["variants"]:
                for model in SPEC["models"]:
                    g = pred[(pred["variant"] == variant) & (pred["h"] == h) & (pred["model"] == model)]
                    w = g.pivot(index="date", columns="feature_set", values="yhat").sort_index()
                    meta = g[g["feature_set"] == "A"].set_index("date").sort_index()
                    assert len(w) == n and not w.isna().any().any() and w.index.equals(meta.index)
                    yv, scale = meta["y"].to_numpy(float), meta["scale"].to_numpy(float)
                    e_a, e_b = yv - w["A"].to_numpy(float), yv - w["B"].to_numpy(float)
                    lev_a, lev_b = metric_levels(e_a, scale), metric_levels(e_b, scale)
                    for metric, s in bootstrap_summary(e_a, e_b, scale, idx, level).items():
                        rows.append({"target": TARGET, "variant": variant, "h": int(h), "model": model,
                                     "metric": metric, "block_role": role, "block_length_days": L, "n_days": n,
                                     "n_resamples": n_res, "seed": seed, "value_A": lev_a[metric],
                                     "value_B": lev_b[metric], **s})
    out = pd.DataFrame(rows)

    # the point estimates of variant a must agree with the published metrics
    pub = pd.read_csv(RES / "metrics.csv")
    pub = pub[(pub["target"] == TARGET) & (pub["subset"] == "all_days")].set_index(["h", "model", "feature_set"])
    chk = out[out["variant"] == "a_published"]
    diff = max(abs(r.value_A - pub.at[(r.h, r.model, "A"), r.metric]) + abs(r.value_B - pub.at[(r.h, r.model, "B"), r.metric])
               for r in chk.itertuples())
    assert diff < 1e-5, f"variant a levels do not reproduce metrics.csv (max diff {diff})"

    out.round(6).to_csv(RES / "ci_b_minus_a.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    show = out[["variant", "h", "model", "metric", "block_role", "block_length_days", "change_pct", "ci_lo_pct",
                "ci_hi_pct", "boot_se_pct", "mde80_pct", "mde80_family3_pct"]]
    print(show.round(2).to_string(index=False))
    print(f"variant a levels vs metrics.csv: max |diff| = {diff:.2e}; done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
