"""Reproducibility check of the frozen backtest (added 2026-11-16 with the post hoc analyses).

The main forecasts are recomputed in memory with the current code (statistical models, ML models with the
feature sets A and B, leakage control; three targets, three horizons) and compared with
results/predictions.csv. NOTHING is rewritten except the report of this check.

Purpose: src/features.py and src/evaluate.py were extended for the post hoc analyses of 2026-11-16; the
frozen feature sets and the main forecasts must be unchanged (tolerance 1e-10 in units of the target).

Output: results/reproducibility_check.csv (one row per target, horizon, model and feature set)
Run from repo root: .venv/Scripts/python.exe src/reproducibility_check.py   (about 7 minutes)
"""

from __future__ import annotations

import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest import CFG, log, ml_predictions, stat_predictions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TOLERANCE = 1e-10


def main() -> None:
    t0 = time.time()
    daily = pd.read_parquet(ROOT / "data" / "processed" / "daily_kpis.parquet")
    sp = CFG["split"]
    test_dates = pd.date_range(sp["test_start"], sp["test_end"], freq="D")
    horizons = CFG["horizons"]
    targets = [CFG["targets"]["primary"], *CFG["targets"]["secondary"]]
    ml_names = ["ridge", "random_forest", "lightgbm"]
    preds = []
    for target in targets:
        log(f"{target}: statistical models")
        preds += stat_predictions(daily[target].astype(float), test_dates, horizons, target)
        for h, fs in product(horizons, ["A", "B"]):
            log(f"{target}: ML h={h} set={fs}")
            preds += ml_predictions(daily, target, h, fs, ml_names, test_dates, explain=False)[0]
    lc = CFG["features"]["leakage_control"]
    for h in horizons:
        log(f"leakage control h={h}")
        preds += ml_predictions(daily, lc["target"], h, "leaky", lc["models"], test_dates, explain=False)[0]

    new = pd.DataFrame(preds)
    old = pd.read_csv(RES / "predictions.csv", parse_dates=["date", "origin"])
    key = ["target", "h", "model", "feature_set", "date"]
    m = old.merge(new[key + ["origin", "y", "yhat"]], on=key, how="outer", suffixes=("", "_new"), indicator=True)
    assert (m["_merge"] == "both").all() and len(m) == len(old) == len(new), "forecast sets differ"
    assert (m["origin"] == m["origin_new"]).all() and (m["y"] - m["y_new"]).abs().max() == 0
    m["abs_diff"] = (m["yhat"] - m["yhat_new"]).abs()
    out = (m.groupby(["target", "h", "model", "feature_set"], sort=False)
           .agg(n_forecasts=("abs_diff", "size"), max_abs_diff=("abs_diff", "max"),
                n_exactly_equal=("abs_diff", lambda s: int((s == 0).sum()))).reset_index())
    out["tolerance"] = TOLERANCE
    out["within_tolerance"] = out["max_abs_diff"] <= TOLERANCE
    out["checked_on"] = time.strftime("%Y-%m-%d")
    out.to_csv(RES / "reproducibility_check.csv", index=False, float_format="%.3e")

    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(out.to_string(index=False))
    print(f"\nforecasts compared: {len(m)}; overall max |diff| = {m['abs_diff'].max():.3e}; "
          f"configurations outside the tolerance of {TOLERANCE:g}: {int((~out['within_tolerance']).sum())}")
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
