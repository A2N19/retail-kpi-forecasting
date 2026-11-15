"""POST HOC (2026-11-16, after the results were seen): LightGBM hyperparameter sensitivity for daily revenue.

Specification: protocol.yaml, block post_hoc_2026_11_16.lgbm_sensitivity. No existing result file is modified.

Grid (full factorial, 48 configurations, fixed before any of them was run): num_leaves x min_child_samples x
(n_estimators, learning_rate). It contains the protocol configuration and the library defaults. Features,
origins, weekly refit and target days are those of the frozen backtest. NOTHING IS SELECTED: every
configuration is evaluated on the test period and the whole distribution is reported.

Questions
  1. Is the Model B vs Model A conclusion stable over the grid (h = 1, 7)?
  2. Is the anomaly "LightGBM is less accurate at h = 1 than at h = 28" stable over the grid, and where does
     it come from? Diagnostics in results/lgbm_h1_anomaly.csv:
       mae_by_horizon      MAE (unscaled) and MASE of the published ML forecasts by horizon. The target days are
                           the same at every horizon, so a 28-day forecast is an admissible 1-day forecast.
       train_vs_test       in-sample MAE of each weekly refit (mean over refits) vs test MAE, protocol configuration
       h1_minus_h28        mean of |e_h1| - |e_h28| of the protocol configuration by known closed / open days and
                           by month; share of the summed difference on the 10 days with the largest difference
                           (and, added after the first output had been seen, on the 10 days with the smallest
                           difference, the median and a trimmed mean: the difference is heavy-tailed on both sides)
       no_short_lags       h = 1 model trained without the lags 1..6 (weekly lags, rolling statistics, calendar kept)

Outputs: results/lgbm_sensitivity.csv, results/lgbm_sensitivity_summary.csv, results/lgbm_h1_anomaly.csv
Run from repo root: .venv/Scripts/python.exe src/lgbm_sensitivity.py
"""

from __future__ import annotations

import re
import sys
import time
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakage_tests as LT  # noqa: E402
from closed_days import closed_day_mask  # noqa: E402
from evaluate import dm_hln, point_metrics  # noqa: E402
from features import feature_columns, finite_rows, make_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CFG = yaml.safe_load((ROOT / "protocol.yaml").read_text(encoding="utf-8"))
SPEC = CFG["post_hoc_2026_11_16"]["lgbm_sensitivity"]
SEED = CFG["seed"]
TARGET = SPEC["target"]
PROTOCOL = CFG["models"]["lightgbm"]
PARAM_KEYS = ["num_leaves", "min_child_samples", "n_estimators", "learning_rate"]
LIBRARY_DEFAULT = {"num_leaves": 31, "min_child_samples": 20, "n_estimators": 100, "learning_rate": 0.1}
SHORT_LAG = re.compile(r"_lag[1-6]$")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def grid() -> list[dict]:
    g = SPEC["grid"]
    return [{"num_leaves": int(nl), "min_child_samples": int(mcs), "n_estimators": int(ne), "learning_rate": float(lr)}
            for nl, mcs, (ne, lr) in product(g["num_leaves"], g["min_child_samples"], g["trees_and_learning_rate"])]


def lgbm_backtest(daily: pd.DataFrame, h: int, fs: str, params: dict, test_dates: pd.DatetimeIndex,
                  drop_short_lags: bool = False) -> dict:
    """LightGBM forecasts on the frozen schedule (weekly refit, expanding window) for one configuration.

    Mirrors backtest.ml_predictions for the LightGBM model; only the hyperparameters in `params` differ from
    the protocol. Returns the forecasts and the mean in-sample MAE of the refits.
    """
    F = make_features(daily, TARGET, h, fs)
    names = feature_columns(F)
    valid = finite_rows(F)  # computed on the full set, so that every variant uses the same training rows
    if drop_short_lags:
        names = [n for n in names if not SHORT_LAG.search(n)]
    LT.check_lags_respect_horizon(names, h)
    LT.check_no_forbidden_same_period(names)
    step = CFG["split"]["ml_refit_every_days"]
    full = {**PROTOCOL, **params}
    yhat, train_mae = [], []
    for b0 in range(0, len(test_dates), step):
        block = test_dates[b0:b0 + step]
        origin0 = block[0] - pd.Timedelta(days=h)
        train = F[valid & (F.index <= origin0)]
        LT.check_split_chronology(train.index, block[0], h)
        Xtr, ytr = train[names].to_numpy(float), train["y"].to_numpy(float)
        model = lgb.LGBMRegressor(**full, random_state=SEED, deterministic=True, force_row_wise=True, n_jobs=1,
                                  verbose=-1).fit(Xtr, ytr)
        yhat.extend(model.predict(F.loc[block, names].to_numpy(float)))
        train_mae.append(float(np.mean(np.abs(ytr - model.predict(Xtr)))))
    return {"h": h, "feature_set": fs, **params, "drop_short_lags": drop_short_lags, "yhat": np.asarray(yhat),
            "train_mae_mean": float(np.mean(train_mae)), "n_refits": len(train_mae),
            "n_train_first": int((valid & (F.index <= test_dates[0] - pd.Timedelta(days=h))).sum())}


def same(a: dict, b: dict) -> bool:
    return all(a[k] == b[k] for k in PARAM_KEYS)


def main() -> None:
    t0 = time.time()
    daily = pd.read_parquet(ROOT / "data" / "processed" / "daily_kpis.parquet")
    sp = CFG["split"]
    test_dates = pd.date_range(sp["test_start"], sp["test_end"], freq="D")
    horizons = [int(h) for h in SPEC["horizons"]]
    configs = grid()
    protocol = {k: PROTOCOL[k] for k in PARAM_KEYS}
    assert sum(same(c, protocol) for c in configs) == 1 and sum(same(c, LIBRARY_DEFAULT) for c in configs) == 1

    pub = pd.read_csv(RES / "predictions.csv", parse_dates=["date", "origin"])
    pub = pub[pub["target"] == TARGET]
    ref = pub[(pub["model"] == "lightgbm") & (pub["feature_set"] == "A")].set_index(["h", "date"]).sort_index()
    y = {h: ref.loc[h].reindex(test_dates)["y"].to_numpy(float) for h in horizons}
    scale = {h: ref.loc[h].reindex(test_dates)["scale"].to_numpy(float) for h in horizons}

    tasks = [(h, fs, c, False) for c in configs for fs in SPEC["feature_sets"] for h in horizons]
    tasks += [(1, fs, protocol, True) for fs in SPEC["feature_sets"]]  # diagnostic: no short lags at h = 1
    log(f"{len(configs)} configurations, {len(tasks)} backtests")
    runs = Parallel(n_jobs=-2)(delayed(lgbm_backtest)(daily, h, fs, c, test_dates, d) for h, fs, c, d in tasks)

    # ---- the protocol configuration must reproduce the published forecasts
    max_diff = 0.0
    for r in runs:
        if same(r, protocol) and not r["drop_short_lags"]:
            p = pub[(pub["model"] == "lightgbm") & (pub["feature_set"] == r["feature_set"]) & (pub["h"] == r["h"])]
            p = p.set_index("date").reindex(test_dates)["yhat"].to_numpy(float)
            max_diff = max(max_diff, float(np.max(np.abs(p - r["yhat"]))))
    log(f"protocol configuration vs results/predictions.csv: max |diff| = {max_diff:.3e}")
    assert max_diff < 1e-6, "the grid runner does not reproduce the published LightGBM forecasts"

    # ---- per-configuration table
    by = {(r["h"], r["feature_set"], *(r[k] for k in PARAM_KEYS)): r for r in runs if not r["drop_short_lags"]}
    rows = []
    for (h, fs, *pv), r in by.items():
        params = dict(zip(PARAM_KEYS, pv))
        row = {**params, "is_protocol": same(params, protocol), "is_library_default": same(params, LIBRARY_DEFAULT),
               "feature_set": fs, "h": h, **point_metrics(y[h], r["yhat"], scale[h]),
               "train_mae_mean": r["train_mae_mean"], "n_refits": r["n_refits"]}
        row["mase_minus_mase_h28"] = row["mase"] - point_metrics(y[28], by[(28, fs, *pv)]["yhat"], scale[28])["mase"]
        if fs == "B":
            a = by[(h, "A", *pv)]
            e_a, e_b = y[h] - a["yhat"], y[h] - r["yhat"]
            mase_a = float(np.mean(np.abs(e_a) / scale[h]))
            row["mase_change_b_vs_a_pct"] = 100 * (row["mase"] / mase_a - 1)
            for loss in ["se", "ae"]:
                t = dm_hln(e_b, e_a, h, loss)
                row[f"dm_hln_b_vs_a_{loss}"], row[f"p_value_b_vs_a_{loss}"] = t["dm_hln"], t["p_value"]
        rows.append(row)
    tab = pd.DataFrame(rows).sort_values(["feature_set", "h", *PARAM_KEYS]).reset_index(drop=True)
    tab.round(6).to_csv(RES / "lgbm_sensitivity.csv", index=False)

    # ---- summary (key, value, description)
    summ: list[dict] = []

    def add(key, value, description):
        summ.append({"key": key, "value": value, "description": description})

    add("n_configurations", len(configs), "grid size (full factorial)")
    add("protocol_max_abs_diff_vs_predictions_csv", f"{max_diff:.3e}",
        "protocol configuration recomputed by this module vs results/predictions.csv (revenue units)")
    pm = pd.read_csv(RES / "metrics.csv")
    pm = pm[(pm["target"] == TARGET) & (pm["subset"] == "all_days")].set_index(["model", "feature_set", "h"])["mase"]
    for fs in SPEC["feature_sets"]:
        for h in horizons:
            x = tab[(tab.feature_set == fs) & (tab.h == h)]
            add(f"mase_{fs}_h{h}_protocol", round(float(x[x.is_protocol].mase.iloc[0]), 4), "protocol configuration")
            add(f"mase_{fs}_h{h}_library_default", round(float(x[x.is_library_default].mase.iloc[0]), 4),
                "library defaults (31 leaves, min_child_samples 20, 100 trees, learning rate 0.1)")
            add(f"mase_{fs}_h{h}_min", round(float(x.mase.min()), 4), "lowest MASE over the grid (NOT a selected result)")
            add(f"mase_{fs}_h{h}_max", round(float(x.mase.max()), 4), "highest MASE over the grid")
            for other in ["random_forest", "ridge"]:
                add(f"n_configs_{fs}_h{h}_below_{other}", int((x.mase < pm[(other, fs, h)]).sum()),
                    f"configurations with lower MASE than the published {other} (same feature set), of {len(x)}")
        x = tab[(tab.feature_set == fs) & (tab.h == 1)]
        add(f"n_configs_{fs}_h1_worse_than_h28", int((x.mase_minus_mase_h28 > 0).sum()),
            f"configurations in which MASE(h=1) > MASE(h=28), of {len(x)}")
        add(f"gap_h1_h28_{fs}_min", round(float(x.mase_minus_mase_h28.min()), 4), "smallest MASE(h=1) - MASE(h=28)")
        add(f"gap_h1_h28_{fs}_max", round(float(x.mase_minus_mase_h28.max()), 4), "largest MASE(h=1) - MASE(h=28)")
        add(f"gap_h1_h28_{fs}_protocol", round(float(x[x.is_protocol].mase_minus_mase_h28.iloc[0]), 4),
            "MASE(h=1) - MASE(h=28), protocol configuration")
        # marginal view of the grid (added 2026-11-16 after the first output of this module had been seen:
        # the per-configuration table showed that the gap depends on the leaf size and the number of trees)
        for mcs in SPEC["grid"]["min_child_samples"]:
            z = x[x.min_child_samples == mcs]
            add(f"n_configs_{fs}_h1_worse_than_h28_mcs{mcs}", int((z.mase_minus_mase_h28 > 0).sum()),
                f"of the {len(z)} configurations with min_child_samples = {mcs}")
            for h in horizons:
                zh = tab[(tab.feature_set == fs) & (tab.h == h) & (tab.min_child_samples == mcs)]
                add(f"mase_{fs}_h{h}_mean_mcs{mcs}", round(float(zh.mase.mean()), 4),
                    f"mean MASE over the {len(zh)} configurations with min_child_samples = {mcs}")
        for ne, lr in SPEC["grid"]["trees_and_learning_rate"]:
            tag = f"trees{int(ne)}_lr{str(lr).replace('.', '')}"
            z = x[(x.n_estimators == ne) & (x.learning_rate == lr)]
            add(f"n_configs_{fs}_h1_worse_than_h28_{tag}", int((z.mase_minus_mase_h28 > 0).sum()),
                f"of the {len(z)} configurations with {int(ne)} trees and learning rate {lr}")
            for h in horizons:
                zh = tab[(tab.feature_set == fs) & (tab.h == h) & (tab.n_estimators == ne) & (tab.learning_rate == lr)]
                add(f"mase_{fs}_h{h}_mean_{tag}", round(float(zh.mase.mean()), 4),
                    f"mean MASE over the {len(zh)} configurations with {int(ne)} trees and learning rate {lr}")
    b = tab[tab.feature_set == "B"]
    for h in [1, 7]:
        x = b[b.h == h]
        add(f"b_vs_a_h{h}_change_min_pct", round(float(x.mase_change_b_vs_a_pct.min()), 2), "MASE change B vs A, min over grid")
        add(f"b_vs_a_h{h}_change_max_pct", round(float(x.mase_change_b_vs_a_pct.max()), 2), "MASE change B vs A, max over grid")
        add(f"b_vs_a_h{h}_change_median_pct", round(float(x.mase_change_b_vs_a_pct.median()), 2), "median over grid")
        add(f"b_vs_a_h{h}_n_b_lower_mase", int((x.mase_change_b_vs_a_pct < 0).sum()), f"configurations with B below A, of {len(x)}")
        for loss in ["se", "ae"]:
            sig = x[f"p_value_b_vs_a_{loss}"] < 0.05
            add(f"b_vs_a_h{h}_{loss}_n_unadjusted_p_below_05", int(sig.sum()),
                f"configurations with unadjusted two-sided DM-HLN p < 0.05 ({loss}), of {len(x)}")
            add(f"b_vs_a_h{h}_{loss}_n_unadjusted_p_below_05_b_better", int((sig & (x[f"dm_hln_b_vs_a_{loss}"] < 0)).sum()),
                "of which Model B is the more accurate one")
            add(f"b_vs_a_h{h}_{loss}_min_unadjusted_p", round(float(x[f"p_value_b_vs_a_{loss}"].min()), 4),
                "smallest unadjusted p over the grid (no multiplicity adjustment across 48 configurations)")
            distinct = x[sig].drop_duplicates(["mase", "mae", "rmse", f"dm_hln_b_vs_a_{loss}"])
            add(f"b_vs_a_h{h}_{loss}_n_unadjusted_p_below_05_distinct_forecasts", len(distinct),
                "of which distinct forecast series (configurations whose leaf-size limit makes num_leaves irrelevant coincide)")
    pd.DataFrame(summ).to_csv(RES / "lgbm_sensitivity_summary.csv", index=False)

    # ---- anomaly diagnostics (long format)
    diag: list[dict] = []

    def d(diagnostic, feature_set, h, group, metric, value):
        diag.append({"diagnostic": diagnostic, "feature_set": feature_set, "h": h, "group": group,
                     "metric": metric, "value": value})

    allm = pd.read_csv(RES / "metrics.csv")
    allm = allm[(allm["target"] == TARGET) & (allm["subset"] == "all_days") & allm["feature_set"].isin(["A", "B"])]
    for r in allm.itertuples():
        for metric in ["mae", "mase"]:
            d("mae_by_horizon", r.feature_set, r.h, r.model, metric, getattr(r, metric))
    for h in horizons:
        d("mae_by_horizon", "-", h, "mase_scale", "mean_scale", float(scale[h].mean()))
    prot = tab[tab.is_protocol]
    for r in prot.itertuples():
        d("train_vs_test", r.feature_set, r.h, "lightgbm_protocol", "train_mae_mean", r.train_mae_mean)
        d("train_vs_test", r.feature_set, r.h, "lightgbm_protocol", "test_mae", r.mae)
        d("train_vs_test", r.feature_set, r.h, "lightgbm_protocol", "test_over_train", r.mae / r.train_mae_mean)
    closed = closed_day_mask(test_dates)
    pv = tuple(protocol[k] for k in PARAM_KEYS)
    for fs in SPEC["feature_sets"]:
        ae1 = np.abs(y[1] - by[(1, fs, *pv)]["yhat"])
        ae28 = np.abs(y[28] - by[(28, fs, *pv)]["yhat"])
        diff = ae1 - ae28
        d("h1_minus_h28", fs, 1, "all_days", "mean_abs_error_diff", float(diff.mean()))
        d("h1_minus_h28", fs, 1, "all_days", "n_days", len(diff))
        d("h1_minus_h28", fs, 1, "all_days", "share_of_days_h1_worse_pct", 100 * float((diff > 0).mean()))
        # added after the first output had been seen: the top-10 share alone is misleading for a two-sided
        # heavy-tailed difference, so the median and a trimmed mean are reported with it
        order = np.argsort(diff)
        d("h1_minus_h28", fs, 1, "all_days", "median_abs_error_diff", float(np.median(diff)))
        d("h1_minus_h28", fs, 1, "all_days", "mean_abs_error_diff_without_10_largest_and_10_smallest",
          float(diff[order[10:-10]].mean()))
        d("h1_minus_h28", fs, 1, "bottom10_days", "share_of_summed_diff_pct", 100 * float(diff[order[:10]].sum() / diff.sum()))
        for name, mask in [("known_closed_days", closed), ("open_days", ~closed)]:
            d("h1_minus_h28", fs, 1, name, "n_days", int(mask.sum()))
            d("h1_minus_h28", fs, 1, name, "mean_abs_error_diff", float(diff[mask].mean()))
            d("h1_minus_h28", fs, 1, name, "share_of_summed_diff_pct", 100 * float(diff[mask].sum() / diff.sum()))
        for month, idx in pd.Series(np.arange(len(test_dates))).groupby(test_dates.strftime("%Y-%m")):
            d("h1_minus_h28", fs, 1, f"month_{month}", "mean_abs_error_diff", float(diff[idx.to_numpy()].mean()))
        top = np.argsort(diff)[::-1][:10]
        d("h1_minus_h28", fs, 1, "top10_days", "share_of_summed_diff_pct", 100 * float(diff[top].sum() / diff.sum()))
        for rank, i in enumerate(top, 1):
            d("h1_minus_h28", fs, 1, f"top10_day_{rank:02d}_{test_dates[i].date()}", "abs_error_diff", float(diff[i]))
        full = by[(1, fs, *pv)]
        short = next(r for r in runs if r["drop_short_lags"] and r["feature_set"] == fs)
        for name, r in [("all_lags", full), ("no_short_lags", short)]:
            m = point_metrics(y[1], r["yhat"], scale[1])
            for metric in ["mase", "mae", "rmse"]:
                d("no_short_lags", fs, 1, name, metric, m[metric])
            d("no_short_lags", fs, 1, name, "train_mae_mean", r["train_mae_mean"])
        t = dm_hln(y[1] - short["yhat"], y[1] - full["yhat"], 1, "ae")
        d("no_short_lags", fs, 1, "no_short_lags_vs_all_lags", "dm_hln_ae", t["dm_hln"])
        d("no_short_lags", fs, 1, "no_short_lags_vs_all_lags", "p_value_ae_unadjusted", t["p_value"])
    pd.DataFrame(diag).round(6).to_csv(RES / "lgbm_h1_anomaly.csv", index=False)

    pd.set_option("display.width", 250, "display.max_rows", 400)
    print(pd.DataFrame(summ).to_string(index=False))
    dd = pd.DataFrame(diag)
    print(dd[~dd.group.str.startswith("top10_day_")].to_string(index=False))
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
