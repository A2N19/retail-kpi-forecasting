"""POST HOC (2026-11-16): placebo calibration of the nested-model tests (Clark-West and DM-HLN).

Specification: protocol.yaml, block post_hoc_2026_11_16.cw_placebo. ADDED AFTER the Clark-West results of
src/effect_sizes.py had been seen (the test rejected mainly for LightGBM, also where Model B has the larger
MSE). No existing result file is modified.

Placebo: the four driver KPI series are permuted jointly over the calendar days, which removes any relation to
revenue. Model B is then built and backtested exactly as in the protocol; Model A is unchanged. Under this
construction the added features carry no predictive content, so every rejection is a false one.

results/cw_placebo.csv          one row per replication, horizon and model
results/cw_placebo_summary.csv  rejection rates at the 5% level and the position of the real Model B statistic
                                within the placebo distribution (share of replications with a statistic at least
                                as favourable to Model B)

Run from repo root: .venv/Scripts/python.exe src/cw_placebo.py   (about 10 minutes)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest import CFG, log, ml_predictions  # noqa: E402
from evaluate import clark_west, dm_hln  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPEC = CFG["post_hoc_2026_11_16"]["cw_placebo"]
TARGET = SPEC["target"]
DRIVERS = ["orders", "active_customers", "aov", "cancellation_rate"]


def permute_drivers(daily: pd.DataFrame, k: int) -> pd.DataFrame:
    """Copy of `daily` with the driver KPI rows permuted jointly over the days; the target is untouched."""
    rng = np.random.default_rng([int(SPEC["seed"]), k])
    out = daily.copy()
    out[DRIVERS] = daily[DRIVERS].to_numpy()[rng.permutation(len(daily))]
    return out


def compare(y: np.ndarray, f_a: np.ndarray, f_b: np.ndarray, scale: np.ndarray, h: int) -> dict:
    """The statistics of the main analysis for one pair of forecast series (B vs A)."""
    e_a, e_b = y - f_a, y - f_b
    se, ae = dm_hln(e_b, e_a, h, "se"), dm_hln(e_b, e_a, h, "ae")
    cw = clark_west(y, f_a, f_b, h)
    return {"mase_change_pct": 100 * (np.mean(np.abs(e_b) / scale) / np.mean(np.abs(e_a) / scale) - 1),
            "mse_change_pct": 100 * (np.mean(e_b ** 2) / np.mean(e_a ** 2) - 1),
            "dm_hln_se": se["dm_hln"], "p_value_se": se["p_value"], "dm_hln_ae": ae["dm_hln"],
            "p_value_ae": ae["p_value"], "cw_stat": cw["cw_stat"], "cw_p_value": cw["cw_p_value"]}


def one_replication(daily: pd.DataFrame, k: int, h: int, test_dates: pd.DatetimeIndex, models: list[str]) -> pd.DataFrame:
    p, _, _ = ml_predictions(permute_drivers(daily, k), TARGET, h, "B", models, test_dates, explain=False)
    return pd.DataFrame(p).assign(replication=k)


def main() -> None:
    t0 = time.time()
    daily = pd.read_parquet(ROOT / "data" / "processed" / "daily_kpis.parquet")
    sp = CFG["split"]
    test_dates = pd.date_range(sp["test_start"], sp["test_end"], freq="D")
    models, horizons, n_perm = list(SPEC["models"]), [int(h) for h in SPEC["horizons"]], int(SPEC["n_permutations"])

    pub = pd.read_csv(RES / "predictions.csv", parse_dates=["date"])
    pub = pub[(pub["target"] == TARGET) & pub["model"].isin(models) & pub["feature_set"].isin(["A", "B"])]
    ref = pub.pivot_table(index=["h", "model", "date"], columns="feature_set", values="yhat")
    meta = pub[pub["feature_set"] == "A"].set_index(["h", "model", "date"])[["y", "scale"]]

    log(f"{n_perm} permutations x {len(horizons)} horizons")
    frames = Parallel(n_jobs=4)(delayed(one_replication)(daily, k, h, test_dates, models)
                                for k in range(n_perm) for h in horizons)
    plc = pd.concat(frames, ignore_index=True)

    rows, real = [], []
    for h in horizons:
        for m in models:
            a = ref.loc[(h, m)].reindex(test_dates)
            y, scale = (meta.loc[(h, m)].reindex(test_dates)[c].to_numpy(float) for c in ("y", "scale"))
            real.append({"h": h, "model": m, **compare(y, a["A"].to_numpy(float), a["B"].to_numpy(float), scale, h)})
            g = plc[(plc["h"] == h) & (plc["model"] == m)]
            for k, gg in g.groupby("replication"):
                f_b = gg.set_index("date").reindex(test_dates)["yhat"].to_numpy(float)
                rows.append({"replication": int(k), "h": h, "model": m,
                             **compare(y, a["A"].to_numpy(float), f_b, scale, h)})
    out, real = pd.DataFrame(rows), pd.DataFrame(real).set_index(["h", "model"])
    out.round(6).to_csv(RES / "cw_placebo.csv", index=False)

    summ = []
    for (h, m), g in out.groupby(["h", "model"], sort=False):
        r = real.loc[(h, m)]
        n = len(g)
        summ.append({
            "h": h, "model": m, "n_permutations": n,
            "cw_rejection_rate_5pct": float((g["cw_p_value"] < 0.05).mean()),
            "cw_stat_placebo_mean": float(g["cw_stat"].mean()), "cw_stat_placebo_q95": float(g["cw_stat"].quantile(0.95)),
            "cw_stat_real_B": float(r["cw_stat"]), "cw_p_value_real_B": float(r["cw_p_value"]),
            "share_placebo_cw_stat_ge_real_B": float((g["cw_stat"] >= r["cw_stat"]).mean()),
            "dm_se_rejection_rate_5pct_two_sided": float((g["p_value_se"] < 0.05).mean()),
            "dm_ae_rejection_rate_5pct_two_sided": float((g["p_value_ae"] < 0.05).mean()),
            "dm_ae_rejection_rate_5pct_placebo_better": float(((g["p_value_ae"] < 0.05) & (g["dm_hln_ae"] < 0)).mean()),
            "mase_change_placebo_mean_pct": float(g["mase_change_pct"].mean()),
            "mase_change_placebo_min_pct": float(g["mase_change_pct"].min()),
            "mase_change_placebo_max_pct": float(g["mase_change_pct"].max()),
            "mase_change_real_B_pct": float(r["mase_change_pct"]),
            "share_placebo_mase_change_le_real_B": float((g["mase_change_pct"] <= r["mase_change_pct"]).mean()),
        })
    summ = pd.DataFrame(summ)
    summ.round(6).to_csv(RES / "cw_placebo_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(summ.round(3).T.to_string())
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
