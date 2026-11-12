"""POST HOC sensitivity analysis (2026-11-12, conducted after the results were seen): closed days.

Specification: protocol.yaml, block post_hoc_2026_11_12.closed_days. No existing result file is modified.

Question: is the published RQ1 comparison (ML vs ETS / SARIMA, daily revenue) driven by days on which the
retailer is closed? ML models receive calendar features, ETS and SARIMA do not.

Closed-day calendar: Saturdays and England & Wales bank holidays. It depends on the target date only and is
known in advance; it equals the Model A calendar features cal_dow_5 OR cal_holiday.

Variants (target revenue, h = 1 and 7, same 305 target days and origins as the main backtest)
  a_published             forecasts of results/predictions.csv, unchanged
  b_closed_day_rule       every model: forecast = 0 on closed-calendar days, negative forecasts clipped to 0
  c_calendar_aware_sarima rule b applied to SARIMA re-estimated with calendar access:
                            sarima_cal_missing    closed-calendar days are missing observations (primary)
                            sarimax_holiday_exog  bank-holiday indicator as exogenous regressor (cross-check)

MASE denominator: unchanged and identical in all variants = column `scale` of results/predictions.csv
(per forecast origin: in-sample MAE of the seasonal naive, lag 7, on the calendar series y[<= origin]).

Significance: DM-HLN (protocol variance) for variant b only; Holm within horizon x comparison type x loss.
Comparison types: vs_seasonal_naive (ETS, SARIMA, 6 ML; added after the first tables were seen), vs_ets,
vs_sarima, B_vs_A.

Day-type table (closed_days_by_daytype.csv), two different quantities that must not be confused:
  mase_within_day_type          mean scaled absolute error over the days of this type ONLY
  contribution_to_overall_mase  sum of scaled absolute errors on these days / ALL target days; the
                                contributions of the three day types add up to overall_mase

No-Saturday check (closed_days_no_saturday_check.csv, added later the same day): the published forecasts are
tested against ETS (absolute error) without Saturdays, without Saturdays and bank holidays, and without
Saturdays and the zero-revenue days outside the calendar, to see which days separate the published
no-Saturday tests from the tests under rule b.

Outputs (results/): closed_days_metrics.csv, closed_days_by_daytype.csv, dm_tests_closed_days_rule.csv,
predictions_closed_days.csv, closed_days_checks.csv, closed_days_no_saturday_check.csv

Run from repo root: .venv/Scripts/python.exe src/closed_days.py
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import dm_hln, holm, point_metrics  # noqa: E402
from features import UK_BANK_HOLIDAYS, calendar_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CFG = yaml.safe_load((ROOT / "protocol.yaml").read_text(encoding="utf-8"))
SPEC = CFG["post_hoc_2026_11_12"]["closed_days"]
TARGET = SPEC["target"]
HORIZONS = [int(h) for h in SPEC["horizons"]]
ML = ["ridge", "random_forest", "lightgbm"]
KEYS = ["h", "model", "feature_set"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- calendar and rule
def closed_day_mask(dates) -> np.ndarray:
    """True on Saturdays and England & Wales bank holidays. Uses the dates only."""
    idx = pd.DatetimeIndex(dates)
    return np.asarray((idx.day_of_week == 5) | idx.isin(UK_BANK_HOLIDAYS))


def day_type(dates) -> np.ndarray:
    """Calendar-defined day type: bank_holiday, saturday or trading (every other calendar day)."""
    idx = pd.DatetimeIndex(dates)
    return np.select([idx.isin(UK_BANK_HOLIDAYS), idx.day_of_week == 5], ["bank_holiday", "saturday"], "trading")


def apply_closed_day_rule(dates, yhat) -> np.ndarray:
    """Rule b: forecast 0 on closed-calendar days, negative forecasts clipped to 0. Never sees the actuals."""
    out = np.clip(np.asarray(yhat, dtype=float), 0.0, None)
    out[closed_day_mask(dates)] = 0.0
    return out


# ----------------------------------------------------------------------------- variant c: SARIMA
def sarima_forecasts(y: pd.Series, origin: pd.Timestamp, hmax: int, order: tuple, seasonal_order: tuple) -> dict:
    """Forecasts 1..hmax days ahead from `origin`, using y[<= origin] only.

    Returns {model: (forecast array, converged flag)} for
      sarima                published specification (recomputed for a determinism check)
      sarima_cal_missing    closed-calendar days set to missing (estimation on the remaining days)
      sarimax_holiday_exog  bank-holiday indicator as exogenous regressor
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    warnings.filterwarnings("ignore")
    hist = y.loc[:origin]
    assert hist.index[-1] == origin and hist.index.max() <= origin, "history must end at the forecast origin"
    yv = hist.to_numpy(float)
    future = pd.date_range(origin + pd.Timedelta(days=1), periods=hmax, freq="D")
    kw = {"order": tuple(order), "seasonal_order": tuple(seasonal_order)}
    out = {}

    r = SARIMAX(yv, **kw).fit(disp=False)
    out["sarima"] = (np.asarray(r.forecast(hmax)), bool(r.mle_retvals.get("converged", True)))

    y_missing = np.where(closed_day_mask(hist.index), np.nan, yv)
    r = SARIMAX(y_missing, **kw).fit(disp=False)
    out["sarima_cal_missing"] = (np.asarray(r.forecast(hmax)), bool(r.mle_retvals.get("converged", True)))

    x_hist = hist.index.isin(UK_BANK_HOLIDAYS).astype(float).reshape(-1, 1)
    x_future = future.isin(UK_BANK_HOLIDAYS).astype(float).reshape(-1, 1)
    r = SARIMAX(yv, exog=x_hist, **kw).fit(disp=False)
    out["sarimax_holiday_exog"] = (np.asarray(r.forecast(hmax, exog=x_future)),
                                   bool(r.mle_retvals.get("converged", True)))
    return out


def calendar_aware_predictions(y: pd.Series, base: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Raw forecasts of the three SARIMA specifications on the target dates / origins of `base`.

    base: one row per (h, date) with columns origin, y, scale (taken from results/predictions.csv).
    """
    sc = CFG["models"]["sarima"]
    hmax = max(HORIZONS)
    origins = sorted(base["origin"].unique())
    fc = Parallel(n_jobs=-1)(delayed(sarima_forecasts)(y, pd.Timestamp(o), hmax, sc["order"], sc["seasonal_order"])
                             for o in origins)
    fc = dict(zip([pd.Timestamp(o) for o in origins], fc))
    not_converged = {m: sum(not res[m][1] for res in fc.values()) for m in next(iter(fc.values()))}
    rows = []
    for r in base.itertuples(index=False):
        for m, (arr, _) in fc[r.origin].items():
            rows.append({"h": r.h, "model": m, "feature_set": "-", "date": r.date, "origin": r.origin, "y": r.y,
                         "yhat": float(arr[r.h - 1]), "scale": r.scale})
    return pd.DataFrame(rows), {"n_origins": len(origins), **{f"not_converged_{m}": n for m, n in not_converged.items()}}


# ----------------------------------------------------------------------------- evaluation
def metrics_table(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, g in pred.groupby(["variant", *KEYS], sort=False):
        rows.append({**dict(zip(["variant", *KEYS], k)),
                     **point_metrics(g["y"].to_numpy(), g["yhat"].to_numpy(), g["scale"].to_numpy())})
    return pd.DataFrame(rows)


def daytype_table(pred: pd.DataFrame) -> pd.DataFrame:
    """Error by calendar day type.

    mase_within_day_type: MASE computed on the days of this type only (mean scaled absolute error).
    contribution_to_overall_mase: sum of scaled absolute errors on these days divided by ALL target days;
    over the three day types the contributions add up to overall_mase.
    """
    p = pred.assign(ae=(pred["y"] - pred["yhat"]).abs())
    p["sae"] = p["ae"] / p["scale"]
    p["day_type"] = day_type(p["date"])
    n_total = p.groupby(["variant", *KEYS])["sae"].transform("size")
    p["contrib"] = p["sae"] / n_total
    out = (p.groupby(["variant", *KEYS, "day_type"], sort=False)
           .agg(n_days_of_type=("sae", "size"), n_zero_revenue_days=("y", lambda s: int((s == 0).sum())),
                mae_within_day_type=("ae", "mean"), mase_within_day_type=("sae", "mean"),
                contribution_to_overall_mase=("contrib", "sum"))
           .reset_index())
    out["overall_mase"] = out.groupby(["variant", *KEYS])["contribution_to_overall_mase"].transform("sum")
    out["share_of_overall_mase_pct"] = 100 * out["contribution_to_overall_mase"] / out["overall_mase"]
    out.insert(out.columns.get_loc("n_days_of_type") + 1, "n_days_all",
               out.groupby(["variant", *KEYS])["n_days_of_type"].transform("sum"))
    return out


def run_dm_rule(pred_b: pd.DataFrame) -> pd.DataFrame:
    """DM-HLN on rule-adjusted forecasts (protocol variance), Holm within horizon x comparison type x loss.

    vs_seasonal_naive (ETS, SARIMA, 6 ML: one family of 8), vs_ets (6), vs_sarima (6), B_vs_A (3).
    """
    p = pred_b.assign(e=pred_b["y"] - pred_b["yhat"], cfg=pred_b["model"] + "[" + pred_b["feature_set"] + "]")
    rows = []
    for h, g in p.groupby("h"):
        E = g.pivot(index="date", columns="cfg", values="e").sort_index()
        assert not E.isna().any().any(), "all configurations must share the same target dates"
        ml_cfgs = [f"{m}[{fs}]" for m in ML for fs in "AB"]
        comps = [("vs_seasonal_naive", c, "seasonal_naive[-]") for c in ["ets[-]", "sarima[-]", *ml_cfgs]]
        comps += [("vs_ets", c, "ets[-]") for c in ml_cfgs]
        comps += [("vs_sarima", f"{m}[{fs}]", "sarima[-]") for m in ML for fs in "AB"]
        comps += [("B_vs_A", f"{m}[B]", f"{m}[A]") for m in ML]
        for fam, c1, c2 in comps:
            for loss in SPEC["significance"]["losses"]:
                r = dm_hln(E[c1].to_numpy(), E[c2].to_numpy(), int(h), loss, kernel="rectangular")
                rows.append({"target": TARGET, "variant": "b_closed_day_rule", "h": int(h), "family": fam,
                             "loss": loss, "model_1": c1, "model_2": c2, **r})
    dm = pd.DataFrame(rows)
    dm["p_holm"] = dm.groupby(["h", "family", "loss"])["p_value"].transform(holm)
    return dm


def no_saturday_check(pred_a: pd.DataFrame, uncovered_zero_days) -> pd.DataFrame:
    """Why do the published no-Saturday tests (ML vs ETS, absolute error) differ from the tests under rule b?

    The published forecasts (variant a) are tested on three subsets of the target days: without Saturdays
    (reproduces results/dm_tests_no_saturdays.csv), without Saturdays and bank holidays, and without Saturdays
    and the zero-revenue days that the closed-day calendar does not cover. Holm within horizon x subset.
    share_of_summed_loss_diff_on_bank_holidays_pct: part of the summed loss difference (ML minus ETS) of the
    subset that falls on bank holidays (descriptive).
    """
    p = pred_a.assign(e=pred_a["y"] - pred_a["yhat"], cfg=pred_a["model"] + "[" + pred_a["feature_set"] + "]")
    spec = SPEC["no_saturday_check"]
    rows = []
    for h, g in p.groupby("h"):
        E = g.pivot(index="date", columns="cfg", values="e").sort_index()
        not_sat = E.index.day_of_week != 5
        holiday = E.index.isin(UK_BANK_HOLIDAYS)
        uncovered = E.index.isin(pd.DatetimeIndex(uncovered_zero_days))
        subsets = {"no_saturdays": not_sat, "no_saturdays_no_bank_holidays": not_sat & ~holiday,
                   "no_saturdays_no_uncovered_zero_days": not_sat & ~uncovered}
        assert list(subsets) == list(spec["subsets"])
        for name, keep in subsets.items():
            for cfg in [f"{m}[{fs}]" for m in ML for fs in "AB"]:
                for loss in spec["losses"]:
                    e1, e2 = E[cfg].to_numpy(), E["ets[-]"].to_numpy()
                    f = np.abs if loss == "ae" else np.square
                    d = f(e1) - f(e2)
                    r = dm_hln(e1[keep], e2[keep], int(h), loss, kernel="rectangular")
                    rows.append({"target": TARGET, "variant": "a_published", "h": int(h), "family": "vs_ets",
                                 "loss": loss, "subset": name, "model_1": cfg, "model_2": "ets[-]", **r,
                                 "n_bank_holidays_in_subset": int((keep & holiday).sum()),
                                 "share_of_summed_loss_diff_on_bank_holidays_pct":
                                     100 * d[keep & holiday].sum() / d[keep].sum() + 0.0})  # + 0.0: no "-0.0"
    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby(["h", "subset", "loss"])["p_value"].transform(holm)
    return out


# ----------------------------------------------------------------------------- main
def main() -> None:
    t0 = time.time()
    checks: list[dict] = []

    def check(key: str, value, description: str) -> None:
        checks.append({"key": key, "value": value, "description": description})

    pred_all = pd.read_csv(RES / "predictions.csv", parse_dates=["date", "origin"])
    a = pred_all[(pred_all["target"] == TARGET) & pred_all["h"].isin(HORIZONS)
                 & (pred_all["feature_set"] != "leaky")].drop(columns="target").reset_index(drop=True)
    daily = pd.read_parquet(ROOT / "data" / "processed" / "daily_kpis.parquet")
    y = daily[TARGET].astype(float)

    # ---- integrity of the published forecasts used here
    assert (a["origin"] == a["date"] - pd.to_timedelta(a["h"], unit="D")).all(), "origin must equal date - h"
    assert np.allclose(a["y"], y.reindex(a["date"]).to_numpy()), "actuals differ from daily_kpis.parquet"
    dates_per_cfg = a.groupby(KEYS)["date"].apply(lambda s: tuple(sorted(s)))
    for h in HORIZONS:
        assert dates_per_cfg.xs(h, level="h").nunique() == 1, "configurations must share the same target dates"
    check("n_target_days_per_horizon", int(a.groupby(KEYS).size().iloc[0]), "target days per configuration")
    check("origin_equals_date_minus_h", True, "holds for every forecast of results/predictions.csv used here")

    # ---- the closed-day calendar is the information ML models already have (Model A calendar features)
    cal = calendar_features(daily.index)
    same = bool(np.array_equal(closed_day_mask(daily.index), ((cal["cal_dow_5"] == 1) | (cal["cal_holiday"] == 1))))
    assert same
    check("closed_calendar_equals_model_A_features", same, "closed-day mask == cal_dow_5 OR cal_holiday")

    # ---- was the rule knowable in advance? evidence from data before the first forecast origin only
    first_origin = a["origin"].min()
    test_dates = pd.DatetimeIndex(sorted(a["date"].unique()))
    for label, idx in [("pre_test", y.loc[:first_origin].index), ("test", test_dates)]:
        yy, dt = y.reindex(idx), day_type(idx)
        for t in ["saturday", "bank_holiday", "trading"]:
            check(f"{label}_n_{t}", int((dt == t).sum()), f"{label}: calendar days of type {t}")
            check(f"{label}_n_{t}_zero_revenue", int(((dt == t) & (yy.to_numpy() == 0)).sum()),
                  f"{label}: of which zero revenue")
    check("pre_test_period_end", str(first_origin.date()), "pre_test = data up to the first forecast origin (h in 1, 7)")
    other_zero = [str(d.date()) for d in test_dates[(day_type(test_dates) == "trading") & (y.reindex(test_dates) == 0)]]
    check("test_zero_revenue_days_outside_calendar", ";".join(other_zero),
          "zero-revenue test days NOT covered by the rule (not known as closed in advance)")

    # ---- variant a must reproduce results/metrics.csv
    a = a.assign(variant="a_published")
    met_a = metrics_table(a)
    pub = pd.read_csv(RES / "metrics.csv")
    pub = pub[(pub["target"] == TARGET) & (pub["subset"] == "all_days")]
    chk = met_a.merge(pub, on=KEYS, suffixes=("", "_pub"))
    assert len(chk) == len(met_a)
    max_diff = float(max(np.max(np.abs(chk[c] - chk[c + "_pub"])) for c in ["mase", "mae", "rmse", "wape"]))
    assert max_diff < 1e-5, f"variant a does not reproduce metrics.csv (max diff {max_diff})"
    check("variant_a_max_abs_diff_vs_metrics_csv", f"{max_diff:.2e}", "mase/mae/rmse/wape vs results/metrics.csv")

    # ---- variant b: the rule, identical for every model
    b = a.assign(variant="b_closed_day_rule", yhat=apply_closed_day_rule(a["date"], a["yhat"]))
    closed = closed_day_mask(a["date"])
    changed = ~np.isclose(a["yhat"], b["yhat"])
    assert not (changed & ~closed & (a["yhat"] >= 0)).any(), "rule changed a non-negative forecast on an open day"
    check("rule_changes_only_closed_days_or_negative_forecasts", True, "variant b vs a")
    check("n_forecasts_set_to_zero_on_closed_days", int((changed & closed).sum()), "over all configurations, h in 1, 7")
    check("n_negative_forecasts_clipped_on_open_days", int((changed & ~closed).sum()), "over all configurations")
    check("n_negative_forecasts_published", int((a["yhat"] < 0).sum()), "negative revenue forecasts in variant a")

    # ---- variant c: SARIMA with calendar access (raw forecasts, then rule b)
    base = a[a["model"] == "sarima"][["h", "date", "origin", "y", "scale"]]
    log(f"variant c: re-estimating SARIMA at {base['origin'].nunique()} origins (3 specifications)")
    raw_c, info = calendar_aware_predictions(y, base)
    for k, v in info.items():
        check(k, int(v), "SARIMA fits of variant c (optimizer convergence flag)")
    rec = raw_c[raw_c["model"] == "sarima"].merge(a[a["model"] == "sarima"], on=["h", "date"], suffixes=("", "_pub"))
    det = float(np.max(np.abs(rec["yhat"] - rec["yhat_pub"])))
    check("sarima_recomputed_max_abs_diff_vs_published", f"{det:.3e}",
          "published SARIMA recomputed by this module vs results/predictions.csv (revenue units)")
    log(f"determinism check: recomputed SARIMA vs published, max |diff| = {det:.3e}")
    c = raw_c[raw_c["model"] != "sarima"].copy()
    c["yhat_raw"] = c["yhat"]
    c["yhat"] = apply_closed_day_rule(c["date"], c["yhat"])
    c["variant"] = "c_calendar_aware_sarima"

    # ---- outputs
    met = pd.concat([met_a, metrics_table(b), metrics_table(c)], ignore_index=True)
    ref = met_a.set_index(KEYS)["mase"]
    met["mase_change_vs_a_pct"] = [100 * (m / ref[k] - 1) if k in ref.index else np.nan
                                   for k, m in zip(zip(met["h"], met["model"], met["feature_set"]), met["mase"])]
    met.insert(1, "target", TARGET)
    met.round(6).to_csv(RES / "closed_days_metrics.csv", index=False)

    dt = daytype_table(pd.concat([a, b, c], ignore_index=True))
    dt.insert(1, "target", TARGET)
    dt.round(6).to_csv(RES / "closed_days_by_daytype.csv", index=False)

    dm = run_dm_rule(b)
    old = pd.read_csv(RES / "dm_tests.csv")
    old = old[old["target"] == TARGET][["h", "family", "loss", "model_1", "model_2", "mean_loss_diff", "p_holm"]]
    dm = dm.merge(old.rename(columns={"mean_loss_diff": "mean_loss_diff_published", "p_holm": "p_holm_published"}),
                  on=["h", "family", "loss", "model_1", "model_2"], how="left")  # vs_sarima was not tested before
    dm.round(6).to_csv(RES / "dm_tests_closed_days_rule.csv", index=False)

    # ---- published no-Saturday tests vs rule b: which days make the difference?
    ns = no_saturday_check(a, other_zero)
    pub_ns = pd.read_csv(RES / "dm_tests_no_saturdays.csv")
    pub_ns = pub_ns[pub_ns["target"] == TARGET][["h", "family", "loss", "model_1", "model_2", "p_holm"]]
    rep = ns[ns["subset"] == "no_saturdays"].merge(pub_ns, on=["h", "family", "loss", "model_1", "model_2"],
                                                   suffixes=("", "_pub"))
    assert len(rep) == (ns["subset"] == "no_saturdays").sum()
    ns_diff = float(np.max(np.abs(rep["p_holm"] - rep["p_holm_pub"])))
    assert ns_diff < 1e-5, f"no-Saturday subset does not reproduce dm_tests_no_saturdays.csv ({ns_diff})"
    check("no_saturday_check_max_abs_diff_p_holm_vs_published", f"{ns_diff:.2e}",
          "subset no_saturdays of closed_days_no_saturday_check.csv vs results/dm_tests_no_saturdays.csv")
    ns.round(6).to_csv(RES / "closed_days_no_saturday_check.csv", index=False)

    cols =["variant", "h", "model", "feature_set", "date", "origin", "y", "yhat", "scale"]
    out = pd.concat([b[cols], c[cols + ["yhat_raw"]]], ignore_index=True)
    out.insert(1, "target", TARGET)
    out.to_csv(RES / "predictions_closed_days.csv", index=False)
    pd.DataFrame(checks).to_csv(RES / "closed_days_checks.csv", index=False)

    # ---- console summary
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    met["cfg"] = met["model"] + "[" + met["feature_set"] + "]"
    for metric in ["mase", "mae", "wape"]:
        print(f"\n{metric.upper()} by variant")
        print(met.pivot_table(index="cfg", columns=["h", "variant"], values=metric, sort=False).round(3).to_string())
    dt["cfg"] = dt["model"] + "[" + dt["feature_set"] + "]"
    for col in ["mase_within_day_type", "contribution_to_overall_mase"]:
        print(f"\n{col}")
        print(dt.pivot_table(index=["variant", "cfg"], columns=["h", "day_type"], values=col, sort=False)
              .round(3).to_string())
    print("\nDM-HLN, variant b (Holm within horizon x family x loss)")
    print(dm[["h", "family", "loss", "model_1", "model_2", "mean_loss_diff", "dm_hln", "p_holm", "p_holm_published",
              "variance_status"]].round(4).to_string(index=False))
    print("\nPublished forecasts vs ETS on subsets of the target days (Holm within horizon x subset x loss)")
    ns["sig_better"] = (ns["p_holm"] < 0.05) & (ns["mean_loss_diff"] < 0)
    print(ns.groupby(["h", "loss", "subset"], sort=False)
          .agg(n=("n", "first"), n_sig_better=("sig_better", "sum"), min_p_holm=("p_holm", "min"),
               bank_holiday_share_min_pct=("share_of_summed_loss_diff_on_bank_holidays_pct", "min"),
               bank_holiday_share_max_pct=("share_of_summed_loss_diff_on_bank_holidays_pct", "max"))
          .round(4).to_string())
    print("\nchecks")
    print(pd.DataFrame(checks).to_string(index=False))
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
