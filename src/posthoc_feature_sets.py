"""POST HOC (2026-11-16, after the results were seen): forecasts of the feature sets B+, D and D+.

Specification: protocol.yaml, block post_hoc_2026_11_16.feature_sets. No existing result file is modified.

  B+   Model A + symmetric driver features (the other KPIs get the feature types of the target: lags
       lag_set(h), rolling mean and std over 7 and 28 days)              targets: revenue, orders, active customers
  D    calendar + driver features of Model B, no own history of the target                    target: revenue
  D+   calendar + symmetric driver features, no own history of the target                     target: revenue

Models, hyperparameters, origins, weekly refit and target days are those of the frozen backtest
(backtest.ml_predictions is called unchanged, including its runtime leakage checks).
The tests and intervals for these sets are computed by src/effect_sizes.py.

Output: results/predictions_posthoc_sets.csv (same columns as results/predictions.csv)
Run from repo root: .venv/Scripts/python.exe src/posthoc_feature_sets.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest import CFG, M, log, ml_predictions  # noqa: E402
from evaluate import mase_scale, point_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPEC = CFG["post_hoc_2026_11_16"]["feature_sets"]


def main() -> None:
    t0 = time.time()
    daily = pd.read_parquet(ROOT / "data" / "processed" / "daily_kpis.parquet")
    sp = CFG["split"]
    test_dates = pd.date_range(sp["test_start"], sp["test_end"], freq="D")
    preds = []
    for fs, targets in SPEC["targets"].items():
        for target in targets:
            for h in SPEC["horizons"]:
                log(f"post hoc set {fs}: {target} h={h}")
                p, _, _ = ml_predictions(daily, target, int(h), fs, list(SPEC["models"]), test_dates, explain=False)
                preds += p
    pred = pd.DataFrame(preds)
    scales = {(t, o): mase_scale(daily[t].loc[:o].to_numpy(float), M)
              for t, o in pred[["target", "origin"]].drop_duplicates().itertuples(index=False)}
    pred["scale"] = [scales[(t, o)] for t, o in zip(pred["target"], pred["origin"])]

    # same target dates, actuals and MASE scales as the published forecasts
    main_pred = pd.read_csv(RES / "predictions.csv", parse_dates=["date", "origin"])
    ref = main_pred[main_pred["feature_set"] == "A"].drop_duplicates(["target", "h", "date"])
    chk = pred.merge(ref[["target", "h", "date", "origin", "y", "scale"]], on=["target", "h", "date"],
                     suffixes=("", "_main"), how="left")
    assert chk["y_main"].notna().all() and len(chk) == len(pred), "target dates differ from the main backtest"
    assert (chk["origin"] == chk["origin_main"]).all()
    assert (chk["y"] - chk["y_main"]).abs().max() < 1e-9 and (chk["scale"] - chk["scale_main"]).abs().max() < 1e-9

    pred.to_csv(RES / "predictions_posthoc_sets.csv", index=False)
    rows = []
    for k, g in pred.groupby(["target", "feature_set", "model", "h"], sort=False):
        rows.append({**dict(zip(["target", "feature_set", "model", "h"], k)),
                     **point_metrics(g["y"].to_numpy(), g["yhat"].to_numpy(), g["scale"].to_numpy())})
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(pd.DataFrame(rows).pivot_table(index=["target", "feature_set", "model"], columns="h", values="mase",
                                         sort=False).round(4).to_string())
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
