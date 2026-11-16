"""Supplementary tables for the paper (added 2026-11-16), generated from results/*.csv only.

Outputs
  results/supp_point_metrics.csv   MASE, MAE, RMSE and WAPE of every model, feature set, target and horizon
                                   (wide layout of results/metrics.csv, subset all_days, leakage control excluded)
  supplementary/SUPPLEMENT.md      Tables S1-S10; every table names its source file. No number is typed by hand.

All tables except S1 belong to post hoc analyses (protocol.yaml, blocks post_hoc_2026_11_12 and
post_hoc_2026_11_16). h = 28 is descriptive throughout.

Run from repo root (after the analyses): .venv/Scripts/python.exe src/supplement.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "supplementary"
MODEL = {"seasonal_naive": "Seasonal naive", "ets": "ETS", "sarima": "SARIMA", "ridge": "Ridge",
         "random_forest": "Random forest", "lightgbm": "LightGBM"}
ORDER = [("seasonal_naive", "-"), ("ets", "-"), ("sarima", "-"), ("ridge", "A"), ("ridge", "B"),
         ("random_forest", "A"), ("random_forest", "B"), ("lightgbm", "A"), ("lightgbm", "B")]
TARGETS = ["revenue", "orders", "active_customers"]
ML = ["ridge", "random_forest", "lightgbm"]


def fmt(v, nd: int = 3) -> str:
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer() and nd == 0):
        return f"{int(v)}"
    return f"{v:.{nd}f}"


def md_table(df: pd.DataFrame, nd: int | dict = 3) -> str:
    """GitHub-flavoured Markdown table; `nd` = decimals (one number or a dict per column)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" if df[c].dtype == object else "---:" for c in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v, nd.get(c, 3) if isinstance(nd, dict) else nd) for c, v in zip(cols, row)) + " |")
    return "\n".join(lines)


def cfg(model: str, fs: str) -> str:
    return MODEL[model] + ("" if fs == "-" else f" ({fs})")


def point_metrics() -> pd.DataFrame:
    met = pd.read_csv(RES / "metrics.csv")
    met = met[(met["subset"] == "all_days") & (met["feature_set"] != "leaky")]
    w = met.pivot_table(index=["target", "model", "feature_set"], columns="h", values=["mase", "mae", "rmse", "wape"])
    w.columns = [f"{m}_h{h}" for m, h in w.columns]
    w = w.reset_index()
    w["_t"] = w["target"].map({t: i for i, t in enumerate(TARGETS)})
    w["_o"] = [ORDER.index((m, f)) for m, f in zip(w["model"], w["feature_set"])]
    cols = ["target", "model", "feature_set"] + [f"{m}_h{h}" for m in ["mase", "mae", "rmse", "wape"] for h in [1, 7, 28]]
    return w.sort_values(["_t", "_o"])[cols].reset_index(drop=True)


def effect_table(tests: pd.DataFrame, iv: pd.DataFrame, family: str, variant: str, targets: list[str]) -> pd.DataFrame:
    """One row per target, h, set and model: MASE change with interval, DM-HLN and Clark-West p-values."""
    t = tests[(tests.family == family) & (tests.variant == variant) & tests.target.isin(targets)]
    i = iv[(iv.family == family) & (iv.variant == variant) & (iv.statistic == "mase_change_pct")]
    key = ["target", "h", "feature_set", "model"]
    prim = i[i.block_role == "primary"].set_index(key)
    rng = i.groupby(key).agg(lo_min=("ci_lo", "min"), lo_max=("ci_lo", "max"), hi_min=("ci_hi", "min"), hi_max=("ci_hi", "max"))
    se, ae = (t[t.loss == x].set_index(key) for x in ("se", "ae"))
    rows = []
    for k in se.index:
        row = {"target": k[0], "h": k[1], "set": k[2], "model": MODEL[k[3]],
               "ΔMASE %": prim.at[k, "estimate"],
               "95% CI %": f"[{prim.at[k, 'ci_lo']:+.1f}, {prim.at[k, 'ci_hi']:+.1f}]",
               "lower bound over block lengths %": f"{rng.at[k, 'lo_min']:+.1f} to {rng.at[k, 'lo_max']:+.1f}",
               "p DM (SE)": se.at[k, "p_value"], "Holm": se.at[k, "p_holm"],
               "p DM (AE)": ae.at[k, "p_value"], "Holm ": ae.at[k, "p_holm"]}
        if "cw_p_value" in se.columns and not np.isnan(se.at[k, "cw_p_value"]):
            row.update({"p CW (one-sided)": se.at[k, "cw_p_value"], "Holm  ": se.at[k, "cw_p_holm"]})
        rows.append(row)
    out = pd.DataFrame(rows)
    out["_t"] = out["target"].map({t: i for i, t in enumerate(TARGETS)})
    out["_m"] = out["model"].map({MODEL[m]: i for i, m in enumerate(ML)})
    return out.sort_values(["_t", "set", "h", "_m"], kind="stable").drop(columns=["_t", "_m"]).reset_index(drop=True)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pm = point_metrics()
    pm.round(6).to_csv(RES / "supp_point_metrics.csv", index=False)
    S: list[str] = [
        "# Supplementary tables",
        "",
        "Supplement to *Do Lagged Operational KPIs Improve Daily Revenue Forecasts? A Leakage-Safe Ablation on "
        "Online Retail Data*. Generated by `src/supplement.py` from the files in `results/`; no number is typed by "
        "hand. Table S1 belongs to the frozen protocol. Tables S2 to S10 are **post hoc** analyses that were added "
        "after the main results had been seen (`protocol.yaml`, blocks `post_hoc_2026_11_12` and "
        "`post_hoc_2026_11_16`); they show ranges and do not replace the frozen specification. Results for "
        "h = 28 are descriptive. In all comparisons a negative change means that the set with added features is "
        "more accurate than Model A.",
        "",
    ]

    # ---------------- S1
    S += ["## Table S1. MASE, MAE, RMSE and WAPE of all models and horizons", "",
          "Source: `results/metrics.csv` (subset `all_days`); wide copy in `results/supp_point_metrics.csv`. "
          "305 target days per horizon. MAE and RMSE are in units of the target (revenue: pounds sterling).", ""]
    for target in TARGETS:
        x = pm[pm.target == target].copy()
        x.insert(0, "Model", [cfg(m, f) for m, f in zip(x.model, x.feature_set)])
        x = x.drop(columns=["target", "model", "feature_set"])
        x.columns = ["Model"] + [f"{m.upper()} h={h}" for m in ["mase", "mae", "rmse", "wape"] for h in [1, 7, 28]]
        nd = {c: (3 if c.startswith(("MASE", "WAPE")) else (0 if target == "revenue" else 2)) for c in x.columns}
        S += [f"**{target}**", "", md_table(x, nd), ""]

    # ---------------- S2
    sz = pd.read_csv(RES / "structural_zeros_metrics.csv")
    ck = pd.read_csv(RES / "structural_zeros_checks.csv").set_index("key")["value"]
    S += ["## Table S2. Structural zeros: MASE by evaluation and rank of the configurations", "",
          "Source: `results/structural_zeros_metrics.csv`, `results/structural_zeros_checks.csv`. A *known closed "
          "day* is a Saturday or an England & Wales bank holiday (a function of the date; the Model A calendar "
          f"features). The test period has {ck['test_n_known_closed_days']} known closed days, all with zero revenue, "
          f"and {ck['test_n_open_days']} open days. *all*: the protocol evaluation; *open*: the same forecasts on open "
          "days only; *closed*: the same forecasts on known closed days; *rule*: forecast forced to zero on known "
          "closed days, all days. The MASE scale is unchanged. Rank 1 = lowest MASE among the nine configurations. "
          "The ranking on open days and under the rule coincide because no forecast is clipped on an open day.", ""]
    for target in TARGETS:
        x = sz[sz.target == target]
        rows = []
        for m, f in ORDER:
            row = {"Model": cfg(m, f)}
            for h in [1, 7, 28]:
                g = x[(x.model == m) & (x.feature_set == f) & (x.h == h)].set_index("evaluation")
                for ev, lab in [("published_all_days", "all"), ("published_open_days", "open"),
                                ("published_closed_days", "closed"), ("rule_all_days", "rule")]:
                    row[f"h={h} {lab}"] = g.at[ev, "mase"]
                row[f"h={h} rank all→open"] = f"{int(g.at['published_all_days', 'rank_mase'])}→{int(g.at['published_open_days', 'rank_mase'])}"
            rows.append(row)
        S += [f"**{target}**", "", md_table(pd.DataFrame(rows)), ""]

    # ---------------- S3-S6
    tests = pd.read_csv(RES / "effect_sizes_tests.csv")
    iv = pd.read_csv(RES / "effect_sizes_intervals.csv")
    note = ("Source: `results/effect_sizes_tests.csv`, `results/effect_sizes_intervals.csv`. ΔMASE = 100 × "
            "(MASE_set / MASE_A − 1). 95% CI: circular moving-block bootstrap, 10,000 resamples, blocks of 7 days at "
            "h = 1 and 14 days at h = 7; the next column gives the range of the lower bound over block lengths of "
            "7, 14, 21 and 28 days. An improvement larger than the lower bound is excluded at the 95% level. "
            "p DM: two-sided Diebold-Mariano test with the HLN correction, unadjusted, followed by the "
            "Holm-adjusted value. p CW: one-sided Clark-West test (squared error), unadjusted and Holm-adjusted; "
            "derived for linear models, so it is a check for Ridge and a sensitivity analysis only for random "
            "forest and LightGBM (see Table S7).")
    for num, family, title, targets in [
            ("S3", "B_vs_A", "Model B vs Model A, three targets", TARGETS),
            ("S4", "ablation_vs_A", "Model A plus one driver group (and all four = B) vs Model A, revenue; Holm family of 15", ["revenue"]),
            ("S5", "B+_vs_A", "Symmetric driver features (B+) vs Model A, three targets", TARGETS),
            ("S6", "D_vs_A", "Driver features without the revenue history (D, D+) vs Model A, revenue", ["revenue"])]:
        S += [f"## Table {num}. {title}", "", note, ""]
        if family == "D_vs_A":
            S += ["D: calendar plus the driver features of Model B, no revenue lags or rolling statistics. D+: the "
                  "same with the symmetric driver features of B+. These comparisons are not nested, so no Clark-West "
                  "test is reported.", ""]
        for variant, lab in [("published", "published forecasts"), ("closed_day_rule", "closed-day rule")]:
            fams = ["D_vs_A", "D+_vs_A"] if family == "D_vs_A" else [family]
            x = pd.concat([effect_table(tests, iv, f, variant, targets) for f in fams], ignore_index=True)
            if len(targets) == 1:
                x = x.drop(columns="target")
            S += [f"**{lab}**", "", md_table(x, {"ΔMASE %": 1}), ""]

    # ---------------- S7
    pl = pd.read_csv(RES / "cw_placebo_summary.csv")
    x = pd.DataFrame({
        "h": pl.h, "Model": pl.model.map(MODEL), "replications": pl.n_permutations,
        "CW rejection rate": pl.cw_rejection_rate_5pct, "DM (SE) rejection rate": pl.dm_se_rejection_rate_5pct_two_sided,
        "DM (AE) rejection rate": pl.dm_ae_rejection_rate_5pct_two_sided,
        "placebo ΔMASE % mean": pl.mase_change_placebo_mean_pct,
        "placebo ΔMASE % (min to max)": [f"{a:+.1f} to {b:+.1f}" for a, b in zip(pl.mase_change_placebo_min_pct, pl.mase_change_placebo_max_pct)],
        "real B ΔMASE %": pl.mase_change_real_B_pct, "CW stat real B": pl.cw_stat_real_B,
        "placebo CW stat, 95% quantile": pl.cw_stat_placebo_q95,
        "share placebo CW ≥ real B": pl.share_placebo_cw_stat_ge_real_B})
    S += ["## Table S7. Placebo calibration of the nested-model tests (revenue)", "",
          "Source: `results/cw_placebo_summary.csv` (replications in `results/cw_placebo.csv`). The four driver KPI "
          "series are permuted jointly over the calendar days, so they carry no information about revenue; Model B "
          "is rebuilt and backtested as in the protocol and compared with the unchanged Model A. Rejection rate = "
          "share of replications with p < 0.05 (Clark-West one-sided; DM two-sided). A valid test rejects in about "
          "5% of the replications. This check was specified after the Clark-West results had been seen.", "",
          md_table(x, {"real B ΔMASE %": 1, "placebo ΔMASE % mean": 1, "CW stat real B": 2, "placebo CW stat, 95% quantile": 2,
                       "CW rejection rate": 3, "DM (SE) rejection rate": 3, "DM (AE) rejection rate": 3,
                       "share placebo CW ≥ real B": 3}), ""]

    # ---------------- S8
    g = pd.read_csv(RES / "lgbm_sensitivity.csv")
    sm = pd.read_csv(RES / "lgbm_sensitivity_summary.csv").set_index("key")["value"]
    S += ["## Table S8. LightGBM hyperparameter grid (revenue)", "",
          "Source: `results/lgbm_sensitivity.csv`, `results/lgbm_sensitivity_summary.csv`, "
          "`results/lgbm_h1_anomaly.csv`. Full factorial of 48 configurations fixed in advance (num_leaves 7, 15, 31; "
          "min_child_samples 5, 10, 20, 40; trees and learning rate 100/0.05, 300/0.05, 1000/0.05, 100/0.1). Nothing "
          "is selected on the test period: the tables show the whole grid. The protocol configuration is 15 leaves, "
          f"min_child_samples 10, 300 trees, learning rate 0.05 (reproduces the published forecasts, max |diff| = "
          f"{sm['protocol_max_abs_diff_vs_predictions_csv']}).", ""]
    rows = []
    for fs in ["A", "B"]:
        for h in [1, 7, 28]:
            x = g[(g.feature_set == fs) & (g.h == h)]
            rows.append({"Set": fs, "h": h, "protocol": float(x[x.is_protocol].mase.iloc[0]),
                         "library defaults": float(x[x.is_library_default].mase.iloc[0]), "grid min": x.mase.min(),
                         "grid median": x.mase.median(), "grid max": x.mase.max()})
    S += ["**MASE over the grid**", "", md_table(pd.DataFrame(rows)), ""]
    rows = []
    for fs in ["A", "B"]:
        for col, lab in [("min_child_samples", "min_child_samples")]:
            for v, x in g[g.feature_set == fs].groupby(col):
                w = x.groupby("h").mase.mean()
                rows.append({"Set": fs, "grid dimension": f"{lab} = {v}", "mean MASE h=1": w[1], "h=7": w[7], "h=28": w[28],
                             "configs with MASE(h=1) > MASE(h=28)": f"{int((x[x.h == 1].mase_minus_mase_h28 > 0).sum())} of {int((x.h == 1).sum())}"})
        for (ne, lr), x in g[g.feature_set == fs].groupby(["n_estimators", "learning_rate"]):
            w = x.groupby("h").mase.mean()
            rows.append({"Set": fs, "grid dimension": f"{ne} trees, learning rate {lr}", "mean MASE h=1": w[1], "h=7": w[7], "h=28": w[28],
                         "configs with MASE(h=1) > MASE(h=28)": f"{int((x[x.h == 1].mase_minus_mase_h28 > 0).sum())} of {int((x.h == 1).sum())}"})
    S += ["**The 1-day vs 28-day gap by grid dimension** (mean MASE over the configurations that share the value)", "",
          md_table(pd.DataFrame(rows)), ""]
    b = g[(g.feature_set == "B") & g.h.isin([1, 7])]
    rows = []
    for h, x in b.groupby("h"):
        rows.append({"h": h, "ΔMASE % min": x.mase_change_b_vs_a_pct.min(), "median": x.mase_change_b_vs_a_pct.median(),
                     "max": x.mase_change_b_vs_a_pct.max(), "configs with B below A": f"{int((x.mase_change_b_vs_a_pct < 0).sum())} of {len(x)}",
                     "unadjusted p < 0.05 (SE)": int((x.p_value_b_vs_a_se < 0.05).sum()), "smallest p (SE)": x.p_value_b_vs_a_se.min(),
                     "unadjusted p < 0.05 (AE)": int((x.p_value_b_vs_a_ae < 0.05).sum()), "smallest p (AE)": x.p_value_b_vs_a_ae.min()})
    S += ["**Model B vs Model A over the grid** (two-sided DM-HLN, no adjustment across the 48 configurations)", "",
          md_table(pd.DataFrame(rows), {"ΔMASE % min": 1, "median": 1, "max": 1, "smallest p (SE)": 3, "smallest p (AE)": 3}), ""]
    an = pd.read_csv(RES / "lgbm_h1_anomaly.csv")
    x = an[(an.diagnostic == "h1_minus_h28") & ~an.group.str.startswith(("top10_day_", "month_"))]
    x = x[["feature_set", "group", "metric", "value"]].rename(columns={"feature_set": "Set"})
    S += ["**Protocol configuration: |error at h=1| − |error at h=28| by day** (revenue units; positive = the 1-day "
          "forecast is worse)", "", md_table(x, 1), ""]
    x = an[an.diagnostic.isin(["train_vs_test", "no_short_lags"])][["diagnostic", "feature_set", "h", "group", "metric", "value"]]
    S += ["**Training fit and the model without the short lags 1 to 6**", "", md_table(x, 3), ""]

    # ---------------- S9
    dm, bt = pd.read_csv(RES / "dm_tests.csv"), pd.read_csv(RES / "dm_tests_bartlett.csv")
    key = ["target", "h", "family", "loss", "model_1", "model_2"]
    mm = dm.merge(bt, on=key, suffixes=("", "_bartlett"))
    mm = mm[mm.h.isin([1, 7])]
    mm["changed"] = (mm.p_holm < 0.05) != (mm.p_holm_bartlett < 0.05)
    cnt = mm.groupby("h").agg(tests=("changed", "size"), decisions_changed=("changed", "sum")).reset_index()
    ch = mm[mm.changed][key + ["p_holm", "p_holm_bartlett"]].rename(columns={"p_holm": "Holm p, protocol", "p_holm_bartlett": "Holm p, Bartlett"})
    S += ["## Table S9. Protocol variance vs Bartlett weights: decisions that differ", "",
          "Source: `results/dm_tests.csv`, `results/dm_tests_bartlett.csv`. The 204 tests are the main tests at "
          "h = 1 and 7 (three targets × two horizons × 17 comparisons × two losses); the 60 tests of the ablation "
          "are not included. At h = 1 both estimators use the lag-0 variance only and are identical, so a decision "
          "can differ at h = 7 only.", "", md_table(cnt, 0), "", md_table(ch), ""]

    # ---------------- S10
    rp = pd.read_csv(RES / "reproducibility_check.csv")
    x = rp.groupby("model").agg(configurations=("max_abs_diff", "size"), forecasts=("n_forecasts", "sum"),
                                max_abs_diff=("max_abs_diff", "max"), within_tolerance=("within_tolerance", "all")).reset_index()
    x["model"] = x["model"].map(MODEL)
    x["max_abs_diff"] = x["max_abs_diff"].map(lambda v: f"{v:.1e}")
    x["within_tolerance"] = x["within_tolerance"].map(str)
    S += ["## Table S10. Reproducibility of the main forecasts after the post hoc code changes", "",
          "Source: `results/reproducibility_check.csv` (`src/reproducibility_check.py`). The frozen backtest was "
          f"recomputed in memory on {rp.checked_on.iloc[0]} and compared with `results/predictions.csv`, which was "
          f"not rewritten. Tolerance {rp.tolerance.iloc[0]:g} in units of the target.", "", md_table(x, 0), ""]

    (OUT / "SUPPLEMENT.md").write_text("\n".join(S), encoding="utf-8")
    print(f"supplementary/SUPPLEMENT.md: {len(S)} lines; results/supp_point_metrics.csv: {len(pm)} rows")


if __name__ == "__main__":
    main()
