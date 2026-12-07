"""Collect every number quoted in the paper from results/*.csv and generate LaTeX tables.

Outputs
  results/paper_numbers.csv   key, value, source, description  (the paper cites these keys in % comments)
  paper/tab_mase_revenue.tex  Table: MASE for daily revenue, all models x horizons
  paper/tab_b_vs_a.tex        Table: Model B vs Model A for daily revenue (MASE change, 95% bootstrap interval)

Keys of the post hoc analyses of 2026-11-12 (closed days, intervals for B vs A, feature redundancy, run time)
and of 2026-11-16 (effect sizes, Clark-West, placebo, sets B+/D/D+, structural zeros, LightGBM grid) are cited in
main.tex as "% pn: key ..."; paper/check_text.py verifies that each such key exists and that its value is printed
in the same paragraph.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, PAPER = ROOT / "results", ROOT / "paper"
PAPER_H = [1, 7]  # horizons with significance statements in the paper; h=28 is descriptive (see results/h28_inference.md)
LABEL = {"seasonal_naive": "Seasonal naive", "ets": "ETS", "sarima": "SARIMA", "ridge": "Ridge",
         "random_forest": "Random forest", "lightgbm": "LightGBM"}


def main() -> None:
    rows: list[dict] = []

    def add(key, value, source, desc):
        rows.append({"key": key, "value": value, "source": source, "description": desc})

    prof = pd.read_csv(RES / "data_profile.csv").set_index("metric")["value"]
    add("raw_rows", int(prof["n_rows_total"]), "data_profile.csv", "rows in raw file (both sheets)")
    add("overlap_rows", 22523, "cleaning_log.csv:R1", "rows duplicated across sheets")
    add("missing_cust_rev_share_pct", round(100 * float(prof["share_net_revenue_missing_customer_id"]), 1),
        "data_profile.csv", "% of raw net revenue with missing Customer ID")
    log = pd.read_csv(RES / "cleaning_log.csv").set_index("step")
    add("overlap_rows", int(log.at["R1", "n_rows_removed"]), "cleaning_log.csv", "R1 rows removed")
    rows.pop(1)  # keep the value read from the log, not the literal
    add("clean_rows", int(log.at["R7", "n_rows_after"]), "cleaning_log.csv", "rows after R1-R7")
    add("cancel_rows", int(log.at["R8", "n_rows_flagged"]), "cleaning_log.csv", "cancellation rows kept as flag")

    summ = pd.read_csv(RES / "daily_kpis_summary.csv").set_index("kpi")
    add("calendar_days", int(summ.at["calendar", "count"]), "daily_kpis_summary.csv", "days in KPI table")
    add("trading_days", int(summ.at["trading_days", "count"]), "daily_kpis_summary.csv", "trading days")
    add("sat_trading_days", int(summ.at["saturday_trading_days", "count"]), "daily_kpis_summary.csv",
        "Saturdays with sales")
    add("rev_median", round(float(summ.at["revenue", "50%"]), 0), "daily_kpis_summary.csv", "median daily revenue")

    eda = pd.read_csv(RES / "eda_seasonality.csv")
    e = eda[eda.series == "calendar_7day"].set_index("stat")["value"]
    add("acf7", round(float(e["acf_lag7"]), 2), "eda_seasonality.csv", "ACF lag 7, calendar series")
    add("snaive_mae_m7", round(float(e["snaive_mae_m7"]), 0), "eda_seasonality.csv", "in-sample SN MAE m=7")
    add("snaive_mae_m6", round(float(e["snaive_mae_m6"]), 0), "eda_seasonality.csv", "in-sample SN MAE m=6")
    add("naive1_mae", round(float(e["naive1_mae"]), 0), "eda_seasonality.csv", "in-sample naive-1 MAE")

    met = pd.read_csv(RES / "metrics.csv")
    pred_n = met[(met.subset == "all_days")]["n"].unique()
    assert len(pred_n) == 1
    add("test_days", int(pred_n[0]), "metrics.csv", "target days per horizon")
    rv = met[(met.target == "revenue") & (met.subset == "all_days")]

    def mase(model, fs, h, subset="all_days", target="revenue"):
        g = met[(met.target == target) & (met.subset == subset) & (met.model == model)
                & (met.feature_set == fs) & (met.h == h)]
        return float(g["mase"].iloc[0])

    for h in [1, 7, 28]:
        for m, fs in [("seasonal_naive", "-"), ("ets", "-"), ("sarima", "-"), ("random_forest", "A"),
                      ("random_forest", "B"), ("ridge", "A"), ("lightgbm", "A"), ("lightgbm", "B")]:
            add(f"mase_rev_{m}_{fs}_h{h}", round(mase(m, fs, h), 3), "metrics.csv", "revenue MASE, all days")
        add(f"mase_rev_nosat_sn_h{h}", round(mase("seasonal_naive", "-", h, "no_saturdays"), 3), "metrics.csv",
            "revenue MASE excl. Saturdays, seasonal naive")
        add(f"mase_rev_nosat_ridgeA_h{h}", round(mase("ridge", "A", h, "no_saturdays"), 3), "metrics.csv",
            "revenue MASE excl. Saturdays, Ridge A")
        add(f"mase_rev_nosat_rfA_h{h}", round(mase("random_forest", "A", h, "no_saturdays"), 3), "metrics.csv",
            "revenue MASE excl. Saturdays, RF A")
    best = rv[rv.feature_set != "leaky"].loc[lambda d: d.groupby("h")["mase"].idxmin()]
    for _, r in best.iterrows():
        add(f"best_rev_h{r.h}", f"{r.model}[{r.feature_set}]", "metrics.csv", "lowest revenue MASE")
    for h in [1, 7, 28]:
        add(f"wape_rev_rfA_h{h}", round(float(rv[(rv.model == "random_forest") & (rv.feature_set == "A")
                                                 & (rv.h == h)]["wape"].iloc[0]), 3), "metrics.csv", "WAPE RF A")

    dm = pd.read_csv(RES / "dm_tests.csv")
    for h in [1, 7, 28]:
        d = dm[(dm.target == "revenue") & (dm.h == h) & (dm.loss == "se")]
        sn = d[d.family == "vs_seasonal_naive"]
        add(f"n_sig_vs_sn_h{h}", int(((sn.p_holm < 0.05) & (sn.mean_loss_diff < 0)).sum()), "dm_tests.csv",
            "revenue: models significantly better than SN (Holm)")
        add(f"n_vs_sn_h{h}", len(sn), "dm_tests.csv", "revenue: comparisons vs SN")
        et = d[d.family == "vs_ets"]
        add(f"n_sig_vs_ets_h{h}", int(((et.p_holm < 0.05) & (et.mean_loss_diff < 0)).sum()), "dm_tests.csv",
            "revenue: ML models significantly better than ETS (Holm)")
        add(f"n_rawsig_vs_ets_h{h}", int(((et.p_value < 0.05) & (et.mean_loss_diff < 0)).sum()), "dm_tests.csv",
            "revenue: ML better than ETS, unadjusted p<0.05")
        add(f"n_vs_ets_h{h}", len(et), "dm_tests.csv", "revenue: ML comparisons vs ETS")
    sar28 = dm[(dm.target == "revenue") & (dm.h == 28) & (dm.loss == "se") & (dm.model_1 == "sarima[-]")
               & (dm.family == "vs_seasonal_naive")]
    add("p_holm_sarima_vs_sn_h28", round(float(sar28.p_holm.iloc[0]), 3), "dm_tests.csv", "SARIMA vs SN h=28")

    ba = dm[dm.family == "B_vs_A"]
    for loss in ["se", "ae"]:
        b = ba[ba.loss == loss]
        add(f"n_b_vs_a_{loss}", len(b), "dm_tests.csv", f"B vs A tests ({loss})")
        add(f"n_b_better_sig_{loss}", int(((b.p_holm < 0.05) & (b.mean_loss_diff < 0)).sum()), "dm_tests.csv",
            f"B significantly better than A (Holm, {loss})")
        add(f"n_b_worse_sig_{loss}", int(((b.p_holm < 0.05) & (b.mean_loss_diff > 0)).sum()), "dm_tests.csv",
            f"B significantly worse than A (Holm, {loss})")
    dns = pd.read_csv(RES / "dm_tests_no_saturdays.csv")
    bns = dns[dns.family == "B_vs_A"]
    for loss in ["se", "ae"]:
        b = bns[bns.loss == loss]
        add(f"n_b_vs_a_nosat_{loss}", len(b), "dm_tests_no_saturdays.csv", f"B vs A tests excl. Saturdays ({loss})")
        add(f"n_b_sig_any_nosat_{loss}", int((b.p_holm < 0.05).sum()), "dm_tests_no_saturdays.csv",
            f"significant B vs A differences excl. Saturdays ({loss})")
    rf28 = ba[(ba.target == "revenue") & (ba.h == 28) & (ba.model_1 == "random_forest[B]")].set_index("loss")
    add("p_holm_rf28_se", round(float(rf28.at["se", "p_holm"]), 3), "dm_tests.csv", "RF B vs A, revenue h=28, SE")
    add("p_holm_rf28_ae", round(float(rf28.at["ae", "p_holm"]), 3), "dm_tests.csv", "RF B vs A, revenue h=28, AE")

    w = met[(met.subset == "all_days") & met.feature_set.isin(["A", "B"])].pivot_table(
        index=["target", "h", "model"], columns="feature_set", values="mase")
    rel = 100 * (w["B"] - w["A"]) / w["A"]
    add("rel_b_vs_a_min_pct", round(float(rel.min()), 1), "metrics.csv", "min % MASE change B vs A (all targets)")
    add("rel_b_vs_a_max_pct", round(float(rel.max()), 1), "metrics.csv", "max % MASE change B vs A (all targets)")
    rr = rel.loc["revenue"]
    add("rel_b_vs_a_rev_min_pct", round(float(rr.min()), 1), "metrics.csv", "revenue min % change B vs A")
    add("rel_b_vs_a_rev_max_pct", round(float(rr.max()), 1), "metrics.csv", "revenue max % change B vs A")

    leak = pd.read_csv(RES / "leakage_control.csv")
    lk = leak[leak.subset == "all_days"].pivot_table(index=["model", "h"], columns="feature_set", values="mase")
    ratio = lk["B"] / lk["leaky"]
    add("leak_mase_min", round(float(lk["leaky"].min()), 2), "leakage_control.csv", "min MASE with leak")
    add("leak_mase_max", round(float(lk["leaky"].max()), 2), "leakage_control.csv", "max MASE with leak")
    add("legal_mase_min", round(float(lk["B"].min()), 2), "leakage_control.csv", "min MASE legal B (ridge, lgbm)")
    add("legal_mase_max", round(float(lk["B"].max()), 2), "leakage_control.csv", "max MASE legal B (ridge, lgbm)")
    add("leak_ratio_min", round(float(ratio.min()), 1), "leakage_control.csv", "legal/leaky MASE ratio min")
    add("leak_ratio_max", round(float(ratio.max()), 1), "leakage_control.csv", "legal/leaky MASE ratio max")
    lw = leak[leak.subset == "all_days"].pivot_table(index=["model", "h"], columns="feature_set", values="wape")
    add("leak_wape_lgbm_h1", round(float(lw.loc[("lightgbm", 1), "leaky"]), 3), "leakage_control.csv", "WAPE leak")
    add("legal_wape_lgbm_h1", round(float(lw.loc[("lightgbm", 1), "B"]), 3), "leakage_control.csv", "WAPE legal")

    sg = pd.read_csv(RES / "shap_groups.csv")
    drivers = ["orders", "active_customers", "aov", "cancellation_rate"]
    for h in [1, 7, 28]:
        b = sg[(sg.target == "revenue") & (sg.feature_set == "B") & (sg.h == h)].set_index("group")["share"]
        a = sg[(sg.target == "revenue") & (sg.feature_set == "A") & (sg.h == h)].set_index("group")["share"]
        add(f"shap_drivers_B_h{h}_pct", round(100 * float(b[drivers].sum()), 0), "shap_groups.csv",
            "revenue LightGBM B: share of driver groups")
        add(f"shap_calendar_B_h{h}_pct", round(100 * float(b["calendar"]), 0), "shap_groups.csv", "calendar share B")
        add(f"shap_calendar_A_h{h}_pct", round(100 * float(a["calendar"]), 0), "shap_groups.csv", "calendar share A")
        add(f"shap_ownlags_A_h{h}_pct", round(100 * float(a["own_lags"]), 0), "shap_groups.csv", "own lags share A")

    pi = pd.read_csv(RES / "permutation_importance.csv")
    p = pi[(pi.target == "revenue") & (pi.feature_set == "B")]
    for (m, h), g in p.groupby(["model", "h"]):
        add(f"perm_top_{m}_h{h}", g.sort_values("mae_increase_mean").iloc[-1]["group"], "permutation_importance.csv",
            "group with largest MAE increase")

    # ---------------- Holm family sizes (as implemented in backtest.run_dm / ablation.py)
    add("holm_family_size_b_vs_a", int(ba[(ba.target == "revenue") & (ba.h == 1) & (ba.loss == "se")].shape[0]),
        "dm_tests.csv", "tests per Holm family, B vs A (target x h x type x loss)")

    # ---------------- Bartlett sensitivity of the main DM tests
    bt = pd.read_csv(RES / "dm_tests_bartlett.csv")
    mm = dm.merge(bt, on=["target", "h", "family", "loss", "model_1", "model_2"], suffixes=("", "_bart"))
    add("n_dm_tests_total", len(mm), "dm_tests.csv", "all DM tests (both losses)")
    add("n_dm_decisions_changed_bartlett", int(((mm.p_holm < 0.05) != (mm.p_holm_bart < 0.05)).sum()),
        "dm_tests_bartlett.csv", "Holm decisions (alpha .05) that differ between kernels")
    for h in [1, 7, 28]:
        sn = bt[(bt.target == "revenue") & (bt.h == h) & (bt.loss == "se") & (bt.family == "vs_seasonal_naive")]
        add(f"n_sig_vs_sn_bartlett_h{h}", int(((sn.p_holm < 0.05) & (sn.mean_loss_diff < 0)).sum()),
            "dm_tests_bartlett.csv", "revenue: better than SN (Holm, Bartlett)")
        et = bt[(bt.target == "revenue") & (bt.h == h) & (bt.loss == "se") & (bt.family == "vs_ets")]
        add(f"n_sig_vs_ets_bartlett_h{h}", int(((et.p_holm < 0.05) & (et.mean_loss_diff < 0)).sum()),
            "dm_tests_bartlett.csv", "revenue: ML better than ETS (Holm, Bartlett)")
    et28 = bt[(bt.target == "revenue") & (bt.h == 28) & (bt.loss == "se") & (bt.family == "vs_ets")]
    add("p_holm_vs_ets_h28_bartlett_min", round(float(et28.p_holm.min()), 3), "dm_tests_bartlett.csv", "min")
    add("p_holm_vs_ets_h28_bartlett_max", round(float(et28.p_holm.max()), 3), "dm_tests_bartlett.csv", "max")
    rfb = bt[(bt.target == "revenue") & (bt.h == 28) & (bt.loss == "se") & (bt.family == "B_vs_A")
             & (bt.model_1 == "random_forest[B]")]
    add("p_holm_rf28_se_bartlett", round(float(rfb.p_holm.iloc[0]), 3), "dm_tests_bartlett.csv", "RF B vs A h28")
    bb = bt[bt.family == "B_vs_A"]
    add("n_b_sig_any_bartlett", int((bb.p_holm < 0.05).sum()), "dm_tests_bartlett.csv", "B vs A significant, Bartlett")

    # ---------------- feature-group ablation (post hoc)
    ab = pd.read_csv(RES / "ablation_groups.csv")
    abx = ab[ab.feature_set != "A"]
    add("abl_n_tests_per_loss", len(abx), "ablation_groups.csv", "set-vs-A tests per loss and kernel")
    add("abl_holm_family_size", int(len(abx[abx.h == 1])), "ablation_groups.csv", "tests per Holm family (per h, loss)")
    add("abl_change_min_pct", round(float(abx.mase_change_vs_A_pct.min()), 1), "ablation_groups.csv", "min % change")
    add("abl_change_max_pct", round(float(abx.mase_change_vs_A_pct.max()), 1), "ablation_groups.csv", "max % change")
    for col, tag in [("p_holm_se", "se"), ("p_holm_ae", "ae"), ("p_holm_se_bartlett", "se_bartlett"),
                     ("p_holm_ae_bartlett", "ae_bartlett")]:
        better = (abx[col] < 0.05) & (abx[f"mean_loss_diff_{tag}"] < 0)
        worse = (abx[col] < 0.05) & (abx[f"mean_loss_diff_{tag}"] > 0)
        add(f"abl_n_better_sig_{tag}", int(better.sum()), "ablation_groups.csv", f"set better than A ({tag})")
        add(f"abl_n_worse_sig_{tag}", int(worse.sum()), "ablation_groups.csv", f"set worse than A ({tag})")
        add(f"abl_n_sig_h1h7_{tag}", int(((abx[col] < 0.05) & (abx.h < 28)).sum()), "ablation_groups.csv",
            f"significant at h=1,7 ({tag})")
    for model, fs in [("ridge", "A+active_customers"), ("random_forest", "A+cancellation_rate")]:
        r = abx[(abx.h == 28) & (abx.model == model) & (abx.feature_set == fs)].iloc[0]
        tag = f"{model}_{fs.replace('A+', '')}_h28"
        add(f"abl_change_{tag}_pct", round(float(r.mase_change_vs_A_pct), 1), "ablation_groups.csv", "% change")
        add(f"abl_p_holm_se_{tag}", round(float(r.p_holm_se), 3), "ablation_groups.csv", "Holm p, SE, rect.")
        add(f"abl_p_holm_se_bartlett_{tag}", round(float(r.p_holm_se_bartlett), 3), "ablation_groups.csv",
            "Holm p, SE, Bartlett")
    rb = abx[(abx.h == 28) & (abx.model == "random_forest") & (abx.feature_set == "B")].iloc[0]
    add("abl_p_holm_se_rf_B_h28", round(float(rb.p_holm_se), 3), "ablation_groups.csv",
        "RF B vs A h28 in the 15-test ablation family")
    add("abl_determinism_max_diff", float(ab.determinism_max_abs_diff_vs_main.iloc[0]), "ablation_groups.csv",
        "max |yhat diff| recomputed A,B vs main backtest")

    # ---------------- inference restricted to the paper horizons (h=1, 7); Holm families are per horizon,
    # so restricting the horizons does not change any adjusted p-value
    ph = ba[ba.h.isin(PAPER_H)]
    for loss in ["se", "ae"]:
        b = ph[ph.loss == loss]
        add(f"n_b_vs_a_h17_{loss}", len(b), "dm_tests.csv", f"B vs A tests at h=1,7 ({loss})")
        add(f"n_b_better_sig_h17_{loss}", int(((b.p_holm < 0.05) & (b.mean_loss_diff < 0)).sum()), "dm_tests.csv",
            f"B significantly better, h=1,7 ({loss})")
        add(f"n_b_worse_sig_h17_{loss}", int(((b.p_holm < 0.05) & (b.mean_loss_diff > 0)).sum()), "dm_tests.csv",
            f"B significantly worse, h=1,7 ({loss})")
        bn = bns[(bns.loss == loss) & bns.h.isin(PAPER_H)]
        add(f"n_b_vs_a_nosat_h17_{loss}", len(bn), "dm_tests_no_saturdays.csv", f"B vs A excl. Sat, h=1,7 ({loss})")
        add(f"n_b_sig_any_nosat_h17_{loss}", int((bn.p_holm < 0.05).sum()), "dm_tests_no_saturdays.csv",
            f"significant B vs A excl. Sat, h=1,7 ({loss})")
    bb17 = bb[bb.h.isin(PAPER_H)]
    add("n_b_sig_any_bartlett_h17", int((bb17.p_holm < 0.05).sum()), "dm_tests_bartlett.csv", "B vs A, Bartlett, h=1,7")
    rel17 = rel[rel.index.get_level_values("h").isin(PAPER_H)]
    add("rel_b_vs_a_h17_min_pct", round(float(rel17.min()), 1), "metrics.csv", "min % change B vs A, h=1,7, all targets")
    add("rel_b_vs_a_h17_max_pct", round(float(rel17.max()), 1), "metrics.csv", "max % change B vs A, h=1,7, all targets")
    rr17 = rel17.loc["revenue"]
    add("rel_b_vs_a_rev_h17_min_pct", round(float(rr17.min()), 1), "metrics.csv", "revenue min % change, h=1,7")
    add("rel_b_vs_a_rev_h17_max_pct", round(float(rr17.max()), 1), "metrics.csv", "revenue max % change, h=1,7")
    mm17 = mm[mm.h.isin(PAPER_H)]
    add("n_dm_tests_h17", len(mm17), "dm_tests.csv", "all DM tests at h=1,7 (both losses)")
    add("n_dm_decisions_changed_bartlett_h17", int(((mm17.p_holm < 0.05) != (mm17.p_holm_bart < 0.05)).sum()),
        "dm_tests_bartlett.csv", "decisions differing between kernels at h=1,7")
    ab17 = abx[abx.h.isin(PAPER_H)]
    add("abl_change_h17_min_pct", round(float(ab17.mase_change_vs_A_pct.min()), 1), "ablation_groups.csv", "h=1,7")
    add("abl_change_h17_max_pct", round(float(ab17.mase_change_vs_A_pct.max()), 1), "ablation_groups.csv", "h=1,7")
    add("abl_n_tests_h17_per_loss", len(ab17), "ablation_groups.csv", "set-vs-A tests at h=1,7 per loss and kernel")

    # ---------------- loss dependence of the baseline comparisons (revenue, h=1,7)
    for loss in ["se", "ae"]:
        for h in PAPER_H:
            x = dm[(dm.target == "revenue") & (dm.h == h) & (dm.loss == loss)]
            for fam, tag in [("vs_seasonal_naive", "sn"), ("vs_ets", "ets")]:
                f = x[x.family == fam]
                add(f"n_sig_vs_{tag}_{loss}_h{h}", int(((f.p_holm < 0.05) & (f.mean_loss_diff < 0)).sum()),
                    "dm_tests.csv", f"revenue: better than {tag} (Holm, {loss}), of {len(f)}")
    x = dm[(dm.target == "revenue") & (dm.loss == "ae") & (dm.family == "vs_seasonal_naive")]
    for h, m in [(1, "ets[-]"), (7, "ets[-]"), (7, "sarima[-]")]:
        add(f"p_holm_ae_{m[:-3]}_vs_sn_h{h}", round(float(x[(x.h == h) & (x.model_1 == m)].p_holm.iloc[0]), 3),
            "dm_tests.csv", "AE loss, Holm p vs seasonal naive")
    cs = pd.read_csv(RES / "eda_country_share.csv").set_index("Country")
    add("n_countries_clean", len(cs), "eda_country_share.csv", "countries in clean non-cancelled lines")
    # computed from the unrounded columns (2026-11-16: the rounded share_revenue 0.8535 had been rounded a
    # second time to 85.4; the share is 85.35%, i.e. 85.3)
    add("uk_share_revenue_pct", round(100 * float(cs.at["United Kingdom", "gross_revenue"] / cs["gross_revenue"].sum()), 1),
        "eda_country_share.csv", "UK share of gross revenue (clean, KPI period), from gross_revenue")
    add("uk_share_lines_pct", round(100 * float(cs.at["United Kingdom", "n_lines"] / cs["n_lines"].sum()), 1),
        "eda_country_share.csv", "UK share of lines (clean, KPI period), from n_lines")

    vs = pd.read_csv(RES / "dm_variance_summary.csv").set_index("h")
    add("dmvar_h28_n_tests", int(vs.at[28, "n_tests"]), "dm_variance_summary.csv", "comparisons diagnosed at h=28")
    add("dmvar_h28_share_below_half_pct", round(100 * float(vs.at[28, "share_rect_below_0_5"]), 0),
        "dm_variance_summary.csv", "% with rectangular variance < 0.5 x lag-0 variance")
    add("dmvar_h28_ratio_min", round(float(vs.at[28, "ratio_rect_min"]), 2), "dm_variance_summary.csv", "min ratio")
    add("dmvar_h28_n_nonpositive", int(vs.at[28, "n_rect_nonpositive"]), "dm_variance_summary.csv",
        "rectangular variance <= 0")
    add("dmvar_h7_ratio_min", round(float(vs.at[7, "ratio_rect_min"]), 2), "dm_variance_summary.csv", "min ratio h=7")
    dv = pd.read_csv(RES / "dm_variance_diagnostics.csv")
    dv28 = dv[dv.h == 28]
    add("dmvar_h28_n_main", int((dv28.family != "ablation_vs_A").sum()), "dm_variance_diagnostics.csv",
        "h=28 SE comparisons of the main tests (3 targets x 17)")
    add("dmvar_h28_n_ablation", int((dv28.family == "ablation_vs_A").sum()), "dm_variance_diagnostics.csv",
        "h=28 SE comparisons of the ablation (revenue)")
    add("dmvar_h28_n_small_positive", int(((dv28.ratio_rect > 0) & (dv28.ratio_rect < 0.5)).sum()),
        "dm_variance_diagnostics.csv", "0 < rect/lag0 ratio < 0.5 (SE)")
    add("dmvar_h28_n_small_or_negative", int((dv28.ratio_rect < 0.5).sum()), "dm_variance_diagnostics.csv",
        "rect variance negative or below half of the lag-0 variance (SE), h=28")
    add("dmvar_h28_n_negative_se", int((dv28.ratio_rect <= 0).sum()), "dm_variance_diagnostics.csv",
        "rect variance <= 0 (SE)")
    fb = pd.read_csv(RES / "dm_fallback_counts.csv")
    add("fallback_h28_ae", int(fb[(fb.h == 28) & (fb.loss == "ae")].n_fallback_gamma0.sum()), "dm_fallback_counts.csv",
        "negative rect variance, AE loss, h=28 (all sources)")
    add("fallback_h17_total", int(fb[fb.h.isin(PAPER_H)].n_fallback_gamma0.sum()), "dm_fallback_counts.csv",
        "negative-variance fallbacks at h=1,7 (all sources, both losses)")
    add("mase_rev_nosat_ridgeB_h1", round(float(met[(met.target == "revenue") & (met.subset == "no_saturdays")
                                                    & (met.model == "ridge") & (met.feature_set == "B")
                                                    & (met.h == 1)].mase.iloc[0]), 3),
        "metrics.csv", "revenue MASE excl. Saturdays, Ridge B, h=1 (lowest on subset)")

    # ---------------- post hoc 2026-11-12: closed days (src/closed_days.py)
    ml = ["ridge", "random_forest", "lightgbm"]
    cdc = pd.read_csv(RES / "closed_days_checks.csv").set_index("key")["value"]
    for k in ["test_n_saturday", "test_n_saturday_zero_revenue", "test_n_bank_holiday",
              "test_n_bank_holiday_zero_revenue", "test_n_trading", "n_origins", "not_converged_sarima"]:
        add(f"cd_{k}", int(cdc[k]), "closed_days_checks.csv", "closed-day analysis: " + k)
    add("cd_test_zero_revenue_days_outside_calendar", cdc["test_zero_revenue_days_outside_calendar"],
        "closed_days_checks.csv", "zero-revenue test days outside the closed-day calendar (Easter Sunday)")
    cdm = pd.read_csv(RES / "closed_days_metrics.csv")
    for h in PAPER_H:
        x = cdm[cdm.h == h]
        for m in ["ets", "sarima"]:
            for variant, tag in [("a_published", "a"), ("b_closed_day_rule", "b")]:
                v = float(x[(x.variant == variant) & (x.model == m)]["mase"].iloc[0])
                add(f"cd_mase_{tag}_{m}_h{h}", round(v, 3), "closed_days_metrics.csv", f"revenue MASE, {variant}")
        # MASE reduction (percent) from the closed-day rule, before vs after, per model group
        key_cols = ["model", "feature_set"]
        chg = (x[x.variant == "a_published"].set_index(key_cols)["mase"].to_frame("a")
               .join(x[x.variant == "b_closed_day_rule"].set_index(key_cols)["mase"].rename("b"), how="inner"))
        red = (1 - chg["b"] / chg["a"]) * 100
        for grp, models in [("stat", ["ets", "sarima"]), ("ml", ml)]:
            r = red[red.index.get_level_values("model").isin(models)].round(0)
            add(f"cd_rule_red_{grp}_min_pct_h{h}", int(r.min()), "closed_days_metrics.csv",
                f"smallest MASE reduction by the closed-day rule, {grp}, percent")
            add(f"cd_rule_red_{grp}_max_pct_h{h}", int(r.max()), "closed_days_metrics.csv",
                f"largest MASE reduction by the closed-day rule, {grp}, percent")
        xb = x[x.variant == "b_closed_day_rule"]
        ets_b = float(xb[xb.model == "ets"]["mase"].iloc[0])
        ml_b = xb[xb.model.isin(ml)]
        add(f"cd_mase_b_ml_min_h{h}", round(float(ml_b["mase"].min()), 3), "closed_days_metrics.csv",
            "lowest MASE of the 6 ML configurations under the closed-day rule")
        add(f"cd_mase_b_ml_max_h{h}", round(float(ml_b["mase"].max()), 3), "closed_days_metrics.csv",
            "highest MASE of the 6 ML configurations under the closed-day rule")
        add(f"cd_n_ml_below_ets_b_h{h}", int((ml_b["mase"] < ets_b).sum()), "closed_days_metrics.csv",
            "ML configurations with lower MASE than ETS under the closed-day rule (of 6)")
        if h == 1:
            near = ml_b[ml_b.model.isin(["ridge", "random_forest"])]["mase"]
            add("cd_ridge_rf_max_gap_vs_ets_b_h1", float(-(-(near - ets_b).abs().max() * 100 // 1) / 100),
                "closed_days_metrics.csv", "largest |MASE gap| of Ridge and RF (A, B) to ETS under the rule, rounded UP")
            lg = ml_b[ml_b.model == "lightgbm"]["mase"]
            add("cd_n_lightgbm_above_ets_b_h1", int((lg > ets_b).sum()), "closed_days_metrics.csv",
                "LightGBM configurations with higher MASE than ETS under the rule (of 2)")
    dmr = pd.read_csv(RES / "dm_tests_closed_days_rule.csv")
    for h in PAPER_H:
        for loss in ["se", "ae"]:
            x = dmr[(dmr.h == h) & (dmr.loss == loss)]
            for fam, tag in [("vs_ets", "ets"), ("vs_seasonal_naive", "sn")]:
                f = x[x.family == fam]
                add(f"cd_n_sig_vs_{tag}_{loss}_h{h}", int(((f.p_holm < 0.05) & (f.mean_loss_diff < 0)).sum()),
                    "dm_tests_closed_days_rule.csv", f"closed-day rule: better than {tag} (Holm, {loss}), of {len(f)}")
    x = dmr[(dmr.h == 7) & (dmr.loss == "se") & (dmr.family == "vs_seasonal_naive")]
    add("cd_n_notsig_vs_sn_se_h7", int((x.p_holm >= 0.05).sum()), "dm_tests_closed_days_rule.csv",
        "closed-day rule: not significant vs seasonal naive, SE, h=7 (of 8)")
    for m, tag in [("ets[-]", "ets"), ("sarima[-]", "sarima"), ("lightgbm[A]", "lightgbmA")]:
        add(f"cd_p_holm_se_{tag}_vs_sn_h7", round(float(x[x.model_1 == m].p_holm.iloc[0]), 3),
            "dm_tests_closed_days_rule.csv", "closed-day rule: Holm p vs seasonal naive, SE, h=7")
    x = dmr[(dmr.h == 7) & (dmr.loss == "ae") & (dmr.family == "vs_ets")]
    add("cd_min_p_holm_vs_ets_ae_h7", round(float(x.p_holm.min()), 3), "dm_tests_closed_days_rule.csv",
        "closed-day rule: smallest Holm p, ML vs ETS, AE, h=7")
    dty = pd.read_csv(RES / "closed_days_by_daytype.csv")
    x = dty[(dty.variant == "a_published") & (dty.h == 1) & (dty.day_type == "trading")]
    add("cd_n_trading_days_daytype_table", int(x["n_days_of_type"].iloc[0]), "closed_days_by_daytype.csv",
        "test days of calendar type trading")
    for m, fs in [("ets", "-"), ("sarima", "-"), ("ridge", "A"), ("random_forest", "A")]:
        v = float(x[(x.model == m) & (x.feature_set == fs)]["mase_within_day_type"].iloc[0])
        add(f"cd_mase_trading_a_{m}_{fs}_h1", round(v, 3), "closed_days_by_daytype.csv",
            "MASE within trading days only (mase_within_day_type), published forecasts, h=1")

    # ---------------- post hoc 2026-11-12: no-Saturday tests vs ETS and the role of bank holidays
    for h in PAPER_H:
        f = dns[(dns.target == "revenue") & (dns.h == h) & (dns.loss == "ae") & (dns.family == "vs_ets")]
        add(f"n_sig_vs_ets_nosat_ae_h{h}", int(((f.p_holm < 0.05) & (f.mean_loss_diff < 0)).sum()),
            "dm_tests_no_saturdays.csv", f"excl. Saturdays: ML better than ETS (Holm, AE), of {len(f)}")
    nsc = pd.read_csv(RES / "closed_days_no_saturday_check.csv")
    x = nsc[(nsc.h == 7) & (nsc.loss == "ae")]
    for subset, tag in [("no_saturdays_no_bank_holidays", "no_bh"), ("no_saturdays_no_uncovered_zero_days", "no_easter")]:
        f = x[x.subset == subset]
        add(f"nosat_{tag}_n_sig_vs_ets_ae_h7", int(((f.p_holm < 0.05) & (f.mean_loss_diff < 0)).sum()),
            "closed_days_no_saturday_check.csv", f"{subset}: ML better than ETS (Holm, AE), h=7, of {len(f)}")
    f = x[x.subset == "no_saturdays"]
    add("nosat_n_bank_holidays", int(f["n_bank_holidays_in_subset"].iloc[0]), "closed_days_no_saturday_check.csv",
        "bank holidays in the no-Saturday subset")
    share = f["share_of_summed_loss_diff_on_bank_holidays_pct"]
    add("nosat_bh_share_h7_min_pct", round(float(share.min()), 0), "closed_days_no_saturday_check.csv",
        "min share of the summed AE difference (ML minus ETS) on bank holidays, h=7")
    add("nosat_bh_share_h7_max_pct", round(float(share.max()), 0), "closed_days_no_saturday_check.csv",
        "max share of the summed AE difference (ML minus ETS) on bank holidays, h=7")

    # ---------------- post hoc 2026-11-12: block-bootstrap intervals for B vs A (src/ci_b_minus_a.py)
    ci = pd.read_csv(RES / "ci_b_minus_a.csv")
    ci = ci[(ci.metric == "mase") & (ci.block_role == "primary")]
    for variant, tag in [("a_published", "a"), ("b_closed_day_rule", "b")]:
        x = ci[ci.variant == variant]
        for r in x.itertuples():
            for col in ["change_pct", "ci_lo_pct", "ci_hi_pct"]:
                add(f"ci_{tag}_{r.model}_h{r.h}_{col}", round(float(getattr(r, col)), 1) + 0.0, "ci_b_minus_a.csv",  # no "-0.0"
                    f"B vs A, MASE, {variant}: {col}")
        add(f"ci_{tag}_n_intervals", len(x), "ci_b_minus_a.csv", f"{variant}: intervals (3 models x h=1,7)")
        add(f"ci_{tag}_n_intervals_including_zero", int(((x.ci_lo_pct < 0) & (x.ci_hi_pct > 0)).sum()),
            "ci_b_minus_a.csv", f"{variant}: 95% intervals that include zero")
        add(f"ci_{tag}_lo_min_pct", round(float(x.ci_lo_pct.min()), 1), "ci_b_minus_a.csv", f"{variant}: lowest lower bound")
        add(f"ci_{tag}_lo_max_pct", round(float(x.ci_lo_pct.max()), 1), "ci_b_minus_a.csv", f"{variant}: highest lower bound")
    xa = ci[ci.variant == "a_published"]
    gains = {m: round(float(-xa[xa.model == m].ci_lo_pct.min()), 1) for m in ml}
    for m in ml:
        add(f"ci_a_max_excluded_gain_{m}_pct", gains[m], "ci_b_minus_a.csv",
            "published forecasts: gains larger than this are outside the 95% interval at h=1 and h=7")
    add("ci_a_max_excluded_gain_min_pct", min(gains.values()), "ci_b_minus_a.csv", "smallest of the three bounds")
    add("ci_a_max_excluded_gain_max_pct", max(gains.values()), "ci_b_minus_a.csv", "largest of the three bounds")
    for h in PAPER_H:
        add(f"ci_block_length_h{h}", int(xa[xa.h == h].block_length_days.iloc[0]), "ci_b_minus_a.csv", "block length, days")
    add("ci_n_resamples", int(xa.n_resamples.iloc[0]), "ci_b_minus_a.csv", "bootstrap resamples")
    brev = ba[(ba.target == "revenue") & ba.h.isin(PAPER_H)]
    add("p_holm_b_vs_a_rev_h17_min", round(float(brev.p_holm.min()), 3), "dm_tests.csv",
        "smallest Holm p, B vs A, revenue, h=1,7, SE and AE")

    # ---------------- post hoc 2026-11-12: linear redundancy of the lagged drivers (src/feature_redundancy.py)
    fr = pd.read_csv(RES / "feature_redundancy.csv")
    three = fr[fr.driver_kpi.isin(["orders", "active_customers", "aov"])]
    canc = fr[fr.driver_kpi == "cancellation_rate"]
    for frame, tag in [(three, "3kpi"), (canc, "cancel")]:
        for col, ctag in [("r2_in_sample_all_trading_days", "in"), ("r2_out_of_sample_test_period", "oos")]:
            add(f"fr_r2_{ctag}_{tag}_min_pct", round(100 * float(frame[col].min()), 0), "feature_redundancy.csv",
                f"min of {col} over lags and h=1,7, in %")
            add(f"fr_r2_{ctag}_{tag}_max_pct", round(100 * float(frame[col].max()), 0), "feature_redundancy.csv",
                f"max of {col} over lags and h=1,7, in %")

    # ---------------- run time (results/run_all_log.csv of the logged full run)
    rl = pd.read_csv(RES / "run_all_log.csv").set_index("step")["seconds"]
    # one decimal as logged: no rounding of x.5 values; the paper states which part of the pipeline was timed
    add("runtime_backtest_s", round(float(rl["backtest"]), 1), "run_all_log.csv", "step backtest, seconds")
    add("runtime_run_all_total_s", round(float(rl["TOTAL"]), 1), "run_all_log.csv",
        "TOTAL of run_all.py (all steps incl. ablation, closed-day analyses, tables, figures, PDF build, tests), seconds")

    # ================= post hoc 2026-11-16 (review response): protocol.yaml, block post_hoc_2026_11_16
    short = {"ridge": "ridge", "random_forest": "rf", "lightgbm": "lgbm"}

    # ---------------- effect sizes, intervals over block lengths, Clark-West (src/effect_sizes.py)
    es = pd.read_csv(RES / "effect_sizes_tests.csv")
    iv = pd.read_csv(RES / "effect_sizes_intervals.csv")
    esp, ivp = es[es.variant == "published"], iv[(iv.variant == "published") & (iv.statistic == "mase_change_pct")]
    eb = esp[esp.family == "B_vs_A"]
    add("es_n_tests_b_vs_a", len(eb), "effect_sizes_tests.csv", "B vs A DM tests at h=1,7 (3 targets x 3 models x 2 h x 2 losses)")
    add("es_p_unadj_b_vs_a_min", round(float(eb.p_value.min()), 3), "effect_sizes_tests.csv",
        "smallest UNADJUSTED two-sided DM-HLN p, B vs A, all targets, h=1,7, both losses")
    add("es_n_unadj_sig_b_vs_a", int((eb.p_value < 0.05).sum()), "effect_sizes_tests.csv", "B vs A tests with unadjusted p < 0.05")
    ib = ivp[ivp.family == "B_vs_A"]
    add("es_n_ci_b_vs_a", int((ib.block_role == "primary").sum()), "effect_sizes_intervals.csv", "B vs A MASE intervals, primary blocks, 3 targets")
    add("es_n_ci_b_vs_a_incl_zero", int(ib[ib.block_role == "primary"].includes_zero.sum()), "effect_sizes_intervals.csv",
        "of which include zero")
    add("es_n_ci_b_vs_a_allblocks", len(ib), "effect_sizes_intervals.csv", "B vs A MASE intervals over block lengths 7,14,21,28")
    add("es_n_ci_b_vs_a_allblocks_incl_zero", int(ib.includes_zero.sum()), "effect_sizes_intervals.csv", "of which include zero")
    add("es_block_length_max", int(ib.block_length_days.max()), "effect_sizes_intervals.csv", "longest block length of the sensitivity range, days")
    worst = {m: round(float(-ib[(ib.target == "revenue") & (ib.model == m)].ci_lo.min()), 1) for m in ml}
    for m in ml:
        add(f"es_excl_gain_allblocks_{short[m]}_pct", worst[m], "effect_sizes_intervals.csv",
            "revenue: gains larger than this are outside the 95% interval at h=1,7 for EVERY block length")
    add("es_excl_gain_allblocks_min_pct", min(worst.values()), "effect_sizes_intervals.csv", "smallest of the three")
    add("es_excl_gain_allblocks_max_pct", max(worst.values()), "effect_sizes_intervals.csv", "largest of the three")
    io = ib[(ib.target != "revenue") & (ib.block_role == "primary")]
    add("es_ci_lo_other_targets_min_pct", round(float(io.ci_lo.min()), 1), "effect_sizes_intervals.csv",
        "orders and active customers, B vs A: lowest lower bound (primary blocks)")
    add("es_ci_lo_other_targets_max_pct", round(float(io.ci_lo.max()), 1), "effect_sizes_intervals.csv", "highest lower bound")
    cw = eb[eb.loss == "se"]
    add("cw_n_tests_b_vs_a", len(cw), "effect_sizes_tests.csv", "Clark-West tests, B vs A, 3 targets, h=1,7")
    add("cw_n_holm_sig_b_vs_a", int((cw.cw_p_holm < 0.05).sum()), "effect_sizes_tests.csv", "Clark-West Holm p < 0.05, B vs A")
    for m in ml:
        x = cw[cw.model == m]
        add(f"cw_n_holm_sig_b_vs_a_{short[m]}", int((x.cw_p_holm < 0.05).sum()), "effect_sizes_tests.csv",
            f"Clark-West Holm p < 0.05, B vs A, {m} (of {len(x)})")
        add(f"cw_n_unadj_sig_b_vs_a_{short[m]}", int((x.cw_p_value < 0.05).sum()), "effect_sizes_tests.csv",
            f"Clark-West unadjusted p < 0.05, B vs A, {m} (of {len(x)})")
    add("cw_n_per_model", int((cw.model == "ridge").sum()), "effect_sizes_tests.csv", "Clark-West tests per model, B vs A")
    cwr = cw[cw.target == "revenue"]
    add("cw_p_holm_rev_lgbm_h7", round(float(cwr[(cwr.model == "lightgbm") & (cwr.h == 7)].cw_p_holm.iloc[0]), 3),
        "effect_sizes_tests.csv", "Clark-West Holm p, LightGBM, revenue, h=7")
    add("cw_p_unadj_rev_ridge_h1", round(float(cwr[(cwr.model == "ridge") & (cwr.h == 1)].cw_p_value.iloc[0]), 3),
        "effect_sizes_tests.csv", "Clark-West unadjusted p, Ridge, revenue, h=1")
    add("cw_p_holm_rev_ridge_h1", round(float(cwr[(cwr.model == "ridge") & (cwr.h == 1)].cw_p_holm.iloc[0]), 3),
        "effect_sizes_tests.csv", "Clark-West Holm p, Ridge, revenue, h=1")
    x = cw[(cw.model == "ridge") & (cw.cw_p_holm < 0.05)]
    add("cw_ridge_holm_sig_case", ";".join(f"{r.target}_h{r.h}" for r in x.itertuples()), "effect_sizes_tests.csv",
        "Ridge B vs A comparisons with Clark-West Holm p < 0.05")
    add("cw_p_holm_ridge_ac_h1", round(float(cw[(cw.model == "ridge") & (cw.target == "active_customers") & (cw.h == 1)].cw_p_holm.iloc[0]), 3),
        "effect_sizes_tests.csv", "Clark-West Holm p, Ridge, active customers, h=1")
    # the test is interpreted for Ridge only, so the Holm family for the paper is the six Ridge comparisons
    from evaluate import holm
    rh = holm(cw[cw.model == "ridge"].cw_p_value.reset_index(drop=True))
    assert len(rh) == 6
    add("cw_ridge_only_holm_min_p", round(float(rh.min()), 3), "effect_sizes_tests.csv",
        "Clark-West, Ridge B vs A: smallest Holm p over the 6 Ridge comparisons")
    add("cw_ridge_only_holm_n_sig", int((rh < 0.05).sum()), "effect_sizes_tests.csv",
        "Clark-West, Ridge B vs A: Holm p < 0.05 over the 6 Ridge comparisons")

    # ---------------- placebo calibration (src/cw_placebo.py)
    pl = pd.read_csv(RES / "cw_placebo_summary.csv")
    add("plc_n_perm", int(pl.n_permutations.iloc[0]), "cw_placebo_summary.csv", "placebo replications per horizon")
    for m in ml:
        x = pl[pl.model == m]
        add(f"plc_cw_rej_{short[m]}_min_pct", round(100 * float(x.cw_rejection_rate_5pct.min()), 0), "cw_placebo_summary.csv",
            f"Clark-West rejection rate at 5% on placebo drivers, {m}: lower of h=1,7, in %")
        add(f"plc_cw_rej_{short[m]}_max_pct", round(100 * float(x.cw_rejection_rate_5pct.max()), 0), "cw_placebo_summary.csv",
            f"Clark-West rejection rate at 5% on placebo drivers, {m}: higher of h=1,7, in %")
        add(f"plc_share_cw_ge_real_{short[m]}_min_pct", round(100 * float(x.share_placebo_cw_stat_ge_real_B.min()), 0),
            "cw_placebo_summary.csv", f"{m}: share of placebo replications with a CW statistic >= that of the real Model B, lower of h=1,7, in %")
        add(f"plc_share_cw_ge_real_{short[m]}_max_pct", round(100 * float(x.share_placebo_cw_stat_ge_real_B.max()), 0),
            "cw_placebo_summary.csv", f"{m}: higher of h=1,7, in %")
    dmr = pl[["dm_se_rejection_rate_5pct_two_sided", "dm_ae_rejection_rate_5pct_two_sided"]]
    add("plc_dm_rej_max_pct", round(100 * float(dmr.max().max()), 0), "cw_placebo_summary.csv",
        "highest two-sided DM-HLN rejection rate on placebo drivers (models, h, losses), in %")
    add("plc_dm_rej_min_pct", round(100 * float(dmr.min().min()), 0), "cw_placebo_summary.csv", "lowest, in %")
    add("plc_mase_change_min_pct", round(float(pl.mase_change_placebo_min_pct.min()), 1), "cw_placebo_summary.csv",
        "placebo-B vs A: lowest MASE change over replications, models and h")
    add("plc_mase_change_max_pct", round(float(pl.mase_change_placebo_max_pct.max()), 1), "cw_placebo_summary.csv", "highest")
    add("plc_share_mase_le_real_min_pct", round(100 * float(pl.share_placebo_mase_change_le_real_B.min()), 0),
        "cw_placebo_summary.csv", "smallest share of placebo replications with a MASE change at least as favourable as the real Model B, in %")
    add("plc_share_mase_le_real_max_pct", round(100 * float(pl.share_placebo_mase_change_le_real_B.max()), 0),
        "cw_placebo_summary.csv", "largest such share, in %")
    lin = pl[pl.model.isin(["ridge", "random_forest"])]
    add("plc_mase_change_mean_ridge_rf_min_pct", round(float(lin.mase_change_placebo_mean_pct.min()), 1), "cw_placebo_summary.csv",
        "Ridge and random forest, h=1,7: lowest mean MASE change of placebo-B vs A")
    add("plc_mase_change_mean_ridge_rf_max_pct", round(float(lin.mase_change_placebo_mean_pct.max()), 1), "cw_placebo_summary.csv",
        "Ridge and random forest, h=1,7: highest mean MASE change of placebo-B vs A")
    plh = pl.set_index(["model", "h"])
    add("plc_mase_change_mean_lgbm_h1_pct", round(float(plh.at[("lightgbm", 1), "mase_change_placebo_mean_pct"]), 1),
        "cw_placebo_summary.csv", "LightGBM, h=1: mean MASE change of placebo-B vs A (negative: noise features lower the MASE)")
    for h in PAPER_H:
        add(f"plc_dm_ae_rej_ridge_h{h}_pct", round(100 * float(plh.at[("ridge", h), "dm_ae_rejection_rate_5pct_two_sided"]), 0),
            "cw_placebo_summary.csv", "Ridge: share of placebo replications in which the two-sided DM-HLN test (AE) rejects, in %")
        add(f"plc_cw_rej_lgbm_h{h}_pct", round(100 * float(plh.at[("lightgbm", h), "cw_rejection_rate_5pct"]), 0),
            "cw_placebo_summary.csv", "LightGBM: Clark-West rejection rate at 5% on placebo drivers, in %")
        add(f"plc_cw_rej_rf_h{h}_pct", round(100 * float(plh.at[("random_forest", h), "cw_rejection_rate_5pct"]), 0),
            "cw_placebo_summary.csv", "random forest: Clark-West rejection rate at 5% on placebo drivers, in %")
    add("plc_n_dm_better_sig", int(round(float((pl.dm_ae_rejection_rate_5pct_placebo_better * pl.n_permutations).sum()))),
        "cw_placebo_summary.csv", "placebo replications x models x h in which placebo-B is significantly MORE accurate (DM, AE)")

    # ---------------- symmetric features (B+) and driver-only sets (D, D+)
    bp, ibp = esp[esp.family == "B+_vs_A"], ivp[(ivp.family == "B+_vs_A") & (ivp.block_role == "primary")]
    add("bp_n_tests", len(bp), "effect_sizes_tests.csv", "B+ vs A DM tests (3 targets, h=1,7, both losses)")
    add("bp_n_holm_sig", int((bp.p_holm < 0.05).sum()), "effect_sizes_tests.csv", "B+ vs A: Holm p < 0.05")
    add("bp_n_holm_sig_better", int(((bp.p_holm < 0.05) & (bp.mean_loss_diff < 0)).sum()), "effect_sizes_tests.csv",
        "of which B+ more accurate")
    x = bp[bp.p_holm < 0.05].iloc[0]
    add("bp_holm_sig_case", f"{x.target}_h{x.h}_{x.model}_{x.loss}", "effect_sizes_tests.csv", "the significant B+ test")
    add("bp_holm_sig_p", round(float(x.p_holm), 3), "effect_sizes_tests.csv", "its Holm p")
    add("bp_holm_sig_mae_change_pct", round(float(x.loss_change_pct), 1), "effect_sizes_tests.csv", "its MAE change (positive: B+ worse)")
    ir = ibp[ibp.target == "revenue"]
    add("bp_rev_change_min_pct", round(float(ir.estimate.min()), 1), "effect_sizes_intervals.csv", "B+ vs A, revenue, MASE change min")
    add("bp_rev_change_max_pct", round(float(ir.estimate.max()), 1), "effect_sizes_intervals.csv", "B+ vs A, revenue, MASE change max")
    add("bp_rev_n_ci", len(ir), "effect_sizes_intervals.csv", "B+ vs A revenue intervals")
    add("bp_rev_n_ci_excl_zero", int((~ir.includes_zero).sum()), "effect_sizes_intervals.csv", "of which exclude zero")
    x = ir[~ir.includes_zero].iloc[0]
    add("bp_rev_ci_excl_case", f"{x.model}_h{x.h}", "effect_sizes_intervals.csv", "the revenue interval that excludes zero")
    add("bp_rev_ci_excl_lo_pct", round(float(x.ci_lo), 1), "effect_sizes_intervals.csv", "its lower bound")
    add("bp_rev_ci_excl_hi_pct", round(float(x.ci_hi), 1), "effect_sizes_intervals.csv", "its upper bound")
    y = bp[(bp.target == "revenue") & (bp.model == x.model) & (bp.h == x.h)].set_index("loss")
    add("bp_rev_ci_excl_p_ae", round(float(y.at["ae", "p_value"]), 3), "effect_sizes_tests.csv", "its unadjusted DM p (AE)")
    add("bp_rev_ci_excl_p_holm_ae", round(float(y.at["ae", "p_holm"]), 3), "effect_sizes_tests.csv", "its Holm DM p (AE)")
    io = ibp[ibp.target != "revenue"]
    add("bp_other_change_min_pct", round(float(io.estimate.min()), 1), "effect_sizes_intervals.csv", "B+ vs A, orders and customers, min")
    add("bp_other_change_max_pct", round(float(io.estimate.max()), 1), "effect_sizes_intervals.csv", "B+ vs A, orders and customers, max")
    add("bp_other_n_worse", int((io.estimate > 0).sum()), "effect_sizes_intervals.csv", f"of {len(io)} with B+ less accurate than A")
    add("bp_other_n", len(io), "effect_sizes_intervals.csv", "B+ vs A comparisons for orders and customers")
    cwp = bp[bp.loss == "se"]
    add("cw_p_holm_bplus_ridge_rev_h1", round(float(cwp[(cwp.model == "ridge") & (cwp.target == "revenue") & (cwp.h == 1)].cw_p_holm.iloc[0]), 3),
        "effect_sizes_tests.csv", "Clark-West Holm p, Ridge, B+ vs A, revenue, h=1")
    add("cw_n_holm_sig_bplus_ridge", int(((cwp.model == "ridge") & (cwp.cw_p_holm < 0.05)).sum()), "effect_sizes_tests.csv",
        "Clark-West Holm p < 0.05, Ridge, B+ vs A (of 6)")
    for fam, tag in [("D_vs_A", "d"), ("D+_vs_A", "dplus")]:
        x, ix = esp[esp.family == fam], ivp[(ivp.family == fam) & (ivp.block_role == "primary")]
        add(f"{tag}_n_tests", len(x), "effect_sizes_tests.csv", f"{fam}: DM tests (revenue, h=1,7, both losses)")
        add(f"{tag}_n_holm_sig", int((x.p_holm < 0.05).sum()), "effect_sizes_tests.csv", f"{fam}: Holm p < 0.05")
        add(f"{tag}_p_unadj_min", round(float(x.p_value.min()), 3), "effect_sizes_tests.csv", f"{fam}: smallest unadjusted p")
        add(f"{tag}_change_min_pct", round(float(ix.estimate.min()), 1), "effect_sizes_intervals.csv", f"{fam}: MASE change min")
        add(f"{tag}_change_max_pct", round(float(ix.estimate.max()), 1), "effect_sizes_intervals.csv", f"{fam}: MASE change max")
        add(f"{tag}_ci_lo_min_pct", round(float(ix.ci_lo.min()), 1), "effect_sizes_intervals.csv", f"{fam}: lowest lower bound")
        add(f"{tag}_ci_hi_max_pct", round(float(ix.ci_hi.max()), 1), "effect_sizes_intervals.csv", f"{fam}: highest upper bound")
        ir2 = ix[ix.model.isin(["ridge", "random_forest"])]
        add(f"{tag}_ridge_rf_change_min_pct", round(float(ir2.estimate.min()), 1), "effect_sizes_intervals.csv", f"{fam}, Ridge and RF: MASE change min")
        add(f"{tag}_ridge_rf_change_max_pct", round(float(ir2.estimate.max()), 1), "effect_sizes_intervals.csv", f"{fam}, Ridge and RF: MASE change max")
        add(f"{tag}_ridge_rf_ci_lo_min_pct", round(float(ir2.ci_lo.min()), 1), "effect_sizes_intervals.csv", f"{fam}, Ridge and RF: lowest lower bound")
        add(f"{tag}_ridge_rf_ci_hi_max_pct", round(float(ir2.ci_hi.max()), 1), "effect_sizes_intervals.csv", f"{fam}, Ridge and RF: highest upper bound")
    add("d_all_n_tests", int(esp.family.isin(["D_vs_A", "D+_vs_A"]).sum()), "effect_sizes_tests.csv", "D and D+ vs A tests together")
    add("d_all_n_holm_sig", int((esp[esp.family.isin(["D_vs_A", "D+_vs_A"])].p_holm < 0.05).sum()), "effect_sizes_tests.csv",
        "D and D+ vs A: Holm p < 0.05")
    # the same comparisons under the closed-day rule
    esr = es[es.variant == "closed_day_rule"]
    add("es_rule_n_tests", len(esr), "effect_sizes_tests.csv", "all set-vs-A DM tests under the closed-day rule")
    add("es_rule_n_holm_sig", int((esr.p_holm < 0.05).sum()), "effect_sizes_tests.csv", "of which Holm p < 0.05")

    # ---------------- structural zeros (src/structural_zeros.py)
    sz = pd.read_csv(RES / "structural_zeros_metrics.csv")
    szc = pd.read_csv(RES / "structural_zeros_checks.csv").set_index("key")["value"]
    add("sz_n_closed", int(szc["test_n_known_closed_days"]), "structural_zeros_checks.csv", "known closed days in the test period")
    add("sz_n_open", int(szc["test_n_open_days"]), "structural_zeros_checks.csv", "open days in the test period")
    szr = sz[sz.target == "revenue"].set_index(["evaluation", "h", "model", "feature_set"])
    for m, fs, tag in [("random_forest", "A", "rfA"), ("ridge", "A", "ridgeA"), ("ridge", "B", "ridgeB"),
                       ("seasonal_naive", "-", "sn"), ("sarima", "-", "sarima"), ("ets", "-", "ets"), ("lightgbm", "B", "lgbmB")]:
        for ev, etag in [("published_open_days", "open"), ("published_closed_days", "closed")]:
            add(f"sz_mase_{etag}_{tag}_h1", round(float(szr.at[(ev, 1, m, fs), "mase"]), 3), "structural_zeros_metrics.csv",
                f"revenue MASE, {ev}, h=1")
    for h in [1, 7, 28]:
        add(f"sz_rank_open_rfA_h{h}", int(szr.at[("published_open_days", h, "random_forest", "A"), "rank_mase"]),
            "structural_zeros_metrics.csv", "rank of random forest (A) by MASE on open days, revenue (1 = best of 9)")
        add(f"sz_best_open_rev_h{h}", szc[f"best_revenue_h{h}_published_open_days"], "structural_zeros_checks.csv",
            "lowest revenue MASE on open days")
        add(f"sz_best_all_rev_h{h}", szc[f"best_revenue_h{h}_published_all_days"], "structural_zeros_checks.csv",
            "lowest revenue MASE on all days (protocol)")
    o1 = sz[(sz.target == "revenue") & (sz.h == 1) & (sz.evaluation == "published_open_days")].sort_values("mase")
    add("sz_open_h1_top6_min", round(float(o1.mase.iloc[0]), 3), "structural_zeros_metrics.csv", "revenue, open days, h=1: best MASE")
    add("sz_open_h1_top6_max", round(float(o1.mase.iloc[5]), 3), "structural_zeros_metrics.csv", "sixth-best MASE")
    add("sz_open_h1_top6", ";".join(f"{r.model}[{r.feature_set}]" for r in o1.head(6).itertuples()),
        "structural_zeros_metrics.csv", "the six configurations with the lowest MASE on open days, h=1")
    cells = [(t_, h) for t_ in ["revenue", "orders", "active_customers"] for h in [1, 7, 28]]
    add("sz_n_cells", len(cells), "structural_zeros_checks.csv", "target x horizon cells")
    add("sz_n_cells_rf_best_all", sum(szc[f"best_{t_}_h{h}_published_all_days"].startswith("random_forest") for t_, h in cells),
        "structural_zeros_checks.csv", "cells in which a random forest has the lowest MASE on all days")
    add("sz_n_cells_rf_best_open", sum(szc[f"best_{t_}_h{h}_published_open_days"].startswith("random_forest") for t_, h in cells),
        "structural_zeros_checks.csv", "cells in which a random forest has the lowest MASE on open days")
    for t_, lab in [("saturday", "saturdays"), ("bank_holiday", "bank_holidays")]:
        nz, n = szc[f"pre_origin_h28_revenue_{t_}_zero_of_total"].split("/")
        add(f"sz_pre_origin_{lab}_zero", int(nz), "structural_zeros_checks.csv",
            f"{lab} with zero revenue up to the first forecast origin (h=28)")
        add(f"sz_pre_origin_{lab}_total", int(n), "structural_zeros_checks.csv", f"all {lab} up to the first forecast origin (h=28)")

    # ---------------- LightGBM grid (src/lgbm_sensitivity.py)
    lg = pd.read_csv(RES / "lgbm_sensitivity_summary.csv").set_index("key")["value"]
    add("lg_n_configs", int(lg["n_configurations"]), "lgbm_sensitivity_summary.csv", "grid size")
    for h in PAPER_H:
        add(f"lg_b_vs_a_h{h}_min_pct", round(float(lg[f"b_vs_a_h{h}_change_min_pct"]), 1), "lgbm_sensitivity_summary.csv", "B vs A MASE change, min over grid")
        add(f"lg_b_vs_a_h{h}_max_pct", round(float(lg[f"b_vs_a_h{h}_change_max_pct"]), 1), "lgbm_sensitivity_summary.csv", "max over grid")
    add("lg_n_unadj_sig_se", int(lg["b_vs_a_h1_se_n_unadjusted_p_below_05"]) + int(lg["b_vs_a_h7_se_n_unadjusted_p_below_05"]),
        "lgbm_sensitivity_summary.csv", "grid configurations x h with unadjusted DM p < 0.05, SE (of 96)")
    add("lg_n_unadj_sig_ae", int(lg["b_vs_a_h1_ae_n_unadjusted_p_below_05"]) + int(lg["b_vs_a_h7_ae_n_unadjusted_p_below_05"]),
        "lgbm_sensitivity_summary.csv", "grid configurations x h with unadjusted DM p < 0.05, AE (of 96)")
    add("lg_n_unadj_sig_ae_distinct", int(lg["b_vs_a_h1_ae_n_unadjusted_p_below_05_distinct_forecasts"])
        + int(lg["b_vs_a_h7_ae_n_unadjusted_p_below_05_distinct_forecasts"]), "lgbm_sensitivity_summary.csv",
        "of which distinct forecast series")
    add("lg_min_unadj_p", round(min(float(lg[f"b_vs_a_h{h}_{l}_min_unadjusted_p"]) for h in PAPER_H for l in ["se", "ae"]), 3),
        "lgbm_sensitivity_summary.csv", "smallest unadjusted DM p over the grid, h=1,7, both losses")
    for fs in "AB":
        add(f"lg_n_h1_worse_{fs}", int(lg[f"n_configs_{fs}_h1_worse_than_h28"]), "lgbm_sensitivity_summary.csv",
            f"set {fs}: configurations with MASE(h=1) > MASE(h=28), of 48")
        add(f"lg_n_h1_worse_{fs}_mcs40", int(lg[f"n_configs_{fs}_h1_worse_than_h28_mcs40"]), "lgbm_sensitivity_summary.csv",
            f"set {fs}: of the 12 configurations with min_child_samples = 40")
    for h in [1, 28]:
        for tag in ["mcs5", "mcs40", "trees100_lr005", "trees1000_lr005"]:
            add(f"lg_mase_A_h{h}_mean_{tag}", round(float(lg[f"mase_A_h{h}_mean_{tag}"]), 3), "lgbm_sensitivity_summary.csv",
                "mean MASE over the 12 configurations sharing this value, set A")
    add("lg_mase_A_h1_min", round(float(lg["mase_A_h1_min"]), 3), "lgbm_sensitivity_summary.csv", "lowest MASE over the grid, set A, h=1 (not a selected result)")
    add("lg_mase_A_h1_max", round(float(lg["mase_A_h1_max"]), 3), "lgbm_sensitivity_summary.csv", "highest MASE over the grid, set A, h=1")
    add("lg_n_A_h1_below_rf", int(lg["n_configs_A_h1_below_random_forest"]), "lgbm_sensitivity_summary.csv",
        "grid configurations below the published random forest (A), h=1")
    an = pd.read_csv(RES / "lgbm_h1_anomaly.csv")
    a1 = an[(an.diagnostic == "h1_minus_h28") & (an.feature_set == "A")].set_index(["group", "metric"])["value"]
    add("lg_anom_share_days_h1_worse_pct", round(float(a1[("all_days", "share_of_days_h1_worse_pct")]), 0), "lgbm_h1_anomaly.csv",
        "protocol LightGBM (A): share of target days on which |e_h1| > |e_h28|, in %")
    add("lg_anom_closed_mean_diff", round(float(a1[("known_closed_days", "mean_abs_error_diff")]), 0), "lgbm_h1_anomaly.csv",
        "mean |e_h1| - |e_h28| on known closed days (negative: 1-day forecast better)")
    add("lg_anom_open_mean_diff", round(float(a1[("open_days", "mean_abs_error_diff")]), 0), "lgbm_h1_anomaly.csv",
        "mean |e_h1| - |e_h28| on open days")
    ns = an[(an.diagnostic == "no_short_lags") & (an.feature_set == "A")].set_index(["group", "metric"])["value"]
    add("lg_anom_mase_no_short_lags", round(float(ns[("no_short_lags", "mase")]), 3), "lgbm_h1_anomaly.csv",
        "protocol LightGBM (A), h=1, trained without lags 1..6")
    add("lg_anom_p_no_short_lags", round(float(ns[("no_short_lags_vs_all_lags", "p_value_ae_unadjusted")]), 3), "lgbm_h1_anomaly.csv",
        "unadjusted DM p (AE), without short lags vs all lags")
    mh = an[(an.diagnostic == "mae_by_horizon") & (an.feature_set == "A") & (an.group == "lightgbm") & (an.metric == "mae")].set_index("h")["value"]
    for h in [1, 28]:
        add(f"lg_mae_A_h{h}", round(float(mh[h]), 0), "lgbm_h1_anomaly.csv", "protocol LightGBM (A): MAE in pounds")

    # ---------------- added after the independent audit of 2026-11-16: unadjusted results of the secondary analyses
    ia = ivp[(ivp.family == "ablation_vs_A") & (ivp.feature_set != "B") & (ivp.block_role == "primary")]
    add("abl_n_ci_single", len(ia), "effect_sizes_intervals.csv", "intervals for A + one driver group vs A (4 groups x 3 models x h=1,7)")
    add("abl_n_ci_single_excl_zero", int((~ia.includes_zero).sum()), "effect_sizes_intervals.csv", "of which exclude zero")
    ea = esp[(esp.family == "ablation_vs_A") & (esp.loss == "ae")].set_index(["h", "model", "feature_set"])
    for (m, fs, tag) in [("ridge", "A+aov", "ridge_aov_h1"), ("random_forest", "A+cancellation_rate", "rf_canc_h1")]:
        r = ia[(ia.h == 1) & (ia.model == m) & (ia.feature_set == fs)].iloc[0]
        assert not r.includes_zero
        add(f"abl_ci_lo_{tag}_pct", round(float(r.ci_lo), 1), "effect_sizes_intervals.csv", f"{fs} vs A, {m}, h=1: lower bound")
        add(f"abl_ci_hi_{tag}_pct", round(float(r.ci_hi), 1), "effect_sizes_intervals.csv", f"{fs} vs A, {m}, h=1: upper bound")
        add(f"abl_p_ae_unadj_{tag}", round(float(ea.at[(1, m, fs), "p_value"]), 3), "effect_sizes_tests.csv",
            f"{fs} vs A, {m}, h=1: unadjusted DM p (AE)")
        add(f"abl_p_ae_holm_{tag}", round(float(ea.at[(1, m, fs), "p_holm"]), 3), "effect_sizes_tests.csv",
            f"{fs} vs A, {m}, h=1: Holm DM p (AE), family of 15")
    idp = ivp[(ivp.family == "D+_vs_A") & (ivp.block_role == "primary")]
    add("dplus_n_ci_excl_zero", int((~idp.includes_zero).sum()), "effect_sizes_intervals.csv", "D+ vs A intervals that exclude zero (of 6)")
    r = idp[~idp.includes_zero].iloc[0]
    add("dplus_ci_excl_case", f"{r.model}_h{r.h}", "effect_sizes_intervals.csv", "the D+ interval that excludes zero")
    add("dplus_ci_excl_lo_pct", round(float(r.ci_lo), 1), "effect_sizes_intervals.csv", "its lower bound")
    add("dplus_ci_excl_hi_pct", round(float(r.ci_hi), 2), "effect_sizes_intervals.csv", "its upper bound (two decimals: it is close to zero)")
    add("d_n_ci_excl_zero", int((~ivp[(ivp.family == "D_vs_A") & (ivp.block_role == "primary")].includes_zero).sum()),
        "effect_sizes_intervals.csv", "D vs A intervals that exclude zero (of 6)")
    cdr = pd.read_csv(RES / "dm_tests_closed_days_rule.csv")
    vsar = cdr[cdr.family == "vs_sarima"]
    add("cd_n_tests_vs_sarima", len(vsar), "dm_tests_closed_days_rule.csv", "closed-day rule: ML vs SARIMA tests (6 configurations x h=1,7 x 2 losses)")
    add("cd_n_sig_better_vs_sarima", int(((vsar.p_holm < 0.05) & (vsar.mean_loss_diff < 0)).sum()), "dm_tests_closed_days_rule.csv",
        "closed-day rule: ML significantly MORE accurate than SARIMA")
    worse = vsar[(vsar.p_holm < 0.05) & (vsar.mean_loss_diff > 0)]
    add("cd_n_sig_worse_vs_sarima", len(worse), "dm_tests_closed_days_rule.csv", "closed-day rule: ML significantly LESS accurate than SARIMA")
    add("cd_sig_worse_vs_sarima_cases", ";".join(f"{r.model_1}_h{r.h}_{r.loss}" for r in worse.itertuples()),
        "dm_tests_closed_days_rule.csv", "these cases")
    for r in worse.itertuples():
        add(f"cd_p_holm_vs_sarima_{r.model_1.replace('[', '').replace(']', '')}_h{r.h}_{r.loss}", round(float(r.p_holm), 3),
            "dm_tests_closed_days_rule.csv", "closed-day rule: Holm p, LightGBM less accurate than SARIMA")
    for h in [1, 7, 28]:
        b = sg[(sg.target == "revenue") & (sg.feature_set == "B") & (sg.h == h)].set_index("group")["share"]
        add(f"shap_rank_calendar_B_h{h}", int(b.rank(ascending=False)["calendar"]), "shap_groups.csv",
            "rank of the calendar group by SHAP share, LightGBM B, revenue (1 = largest of 7 groups)")
        g = pi[(pi.target == "revenue") & (pi.feature_set == "B") & (pi.model == "lightgbm") & (pi.h == h)].set_index("group")["mae_increase_mean"]
        add(f"perm_rank_calendar_lgbm_B_h{h}", int(g.rank(ascending=False)["calendar"]), "permutation_importance.csv",
            "rank of the calendar group by permutation importance, LightGBM B, revenue")
    lgt = pd.read_csv(RES / "lgbm_sensitivity.csv")
    s7 = lgt[(lgt.feature_set == "B") & (lgt.h == 7) & (lgt.p_value_b_vs_a_ae < 0.05)]
    add("lg_n_unadj_sig_ae_b_better", int((s7.dm_hln_b_vs_a_ae < 0).sum()), "lgbm_sensitivity.csv",
        "grid configurations with unadjusted p < 0.05 (AE, h=7) in which Model B is the more accurate one")

    # ---------------- kernel comparison: where can decisions differ?
    add("n_dm_tests_h7", int((mm17.h == 7).sum()), "dm_tests.csv", "main DM tests at h=7 (both losses, 3 targets)")
    add("n_dm_decisions_changed_bartlett_h1", int((((mm17.p_holm < 0.05) != (mm17.p_holm_bart < 0.05)) & (mm17.h == 1)).sum()),
        "dm_tests_bartlett.csv", "decisions differing between kernels at h=1 (weights coincide)")
    add("abl_n_tests_h17_both_losses", 2 * len(ab17), "ablation_groups.csv", "ablation tests at h=1,7, both losses (not part of the 204)")
    add("abl_n_decisions_changed_bartlett_h17", int(((ab17.p_holm_se < 0.05) != (ab17.p_holm_se_bartlett < 0.05)).sum()
                                                    + ((ab17.p_holm_ae < 0.05) != (ab17.p_holm_ae_bartlett < 0.05)).sum()),
        "ablation_groups.csv", "ablation decisions differing between kernels at h=1,7")

    # ---------------- reproducibility of the main forecasts (src/reproducibility_check.py)
    rp = pd.read_csv(RES / "reproducibility_check.csv")
    add("repro_n_forecasts", int(rp.n_forecasts.sum()), "reproducibility_check.csv", "main forecasts recomputed on " + str(rp.checked_on.iloc[0]))
    add("repro_max_abs_diff", float(rp.max_abs_diff.max()), "reproducibility_check.csv", "max |diff| vs results/predictions.csv")
    add("repro_n_outside_tolerance", int((~rp.within_tolerance).sum()), "reproducibility_check.csv", "configurations outside 1e-10")

    out = pd.DataFrame(rows)
    assert out["key"].is_unique, "duplicate keys in paper_numbers"
    out.to_csv(RES / "paper_numbers.csv", index=False)

    # ---------------- Table: ablation
    sets = [("A+orders", "Ord."), ("A+active_customers", "Cust."), ("A+aov", "AOV"),
            ("A+cancellation_rate", "Canc."), ("B", "All")]
    lines = [r"% Generated by src/paper_numbers.py from results/ablation_groups.csv (post hoc analysis)",
             r"\begin{table}[t]", r"\centering", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Feature-group ablation for daily revenue (post hoc): MASE change (\%) relative to Model~A "
             r"when one driver group (orders, active customers, AOV, cancellation rate) or all four (All $=$ "
             r"Model~B) are added. No difference is significant (Holm-adjusted DM-HLN, both losses and variance "
             r"estimators).}",
             r"\label{tab:abl}", r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"$h$ & Model & " + " & ".join(s for _, s in sets) + r" \\", r"\midrule"]
    for h in PAPER_H:
        for m in ["ridge", "random_forest", "lightgbm"]:
            cells = []
            for fs, _ in sets:
                r = abx[(abx.h == h) & (abx.model == m) & (abx.feature_set == fs)].iloc[0]
                v = round(float(r.mase_change_vs_A_pct), 1)
                s = "0.0" if v == 0 else f"${v:+.1f}$"
                cells.append(s + ("$^{*}$" if r.p_holm_se < 0.05 else ""))
            short = {"ridge": "Ridge", "random_forest": "RF", "lightgbm": "LGBM"}[m]
            lines.append(f"{h} & {short} & " + " & ".join(cells) + r" \\")
        if h != PAPER_H[-1]:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PAPER / "tab_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- Table: revenue MASE
    order = [("seasonal_naive", "-"), ("ets", "-"), ("sarima", "-"), ("ridge", "A"), ("ridge", "B"),
             ("random_forest", "A"), ("random_forest", "B"), ("lightgbm", "A"), ("lightgbm", "B")]
    t = rv[rv.feature_set != "leaky"].pivot_table(index=["model", "feature_set"], columns="h", values="mase")
    szo = pd.read_csv(RES / "structural_zeros_metrics.csv")
    szo = szo[(szo.target == "revenue") & (szo.evaluation == "published_open_days")]
    to = szo.pivot_table(index=["model", "feature_set"], columns="h", values="mase")
    n_open = int(szo.n.iloc[0])
    assert (szo.n == n_open).all()
    short = {"seasonal_naive": "Seas.\\ naive", "random_forest": "RF", "lightgbm": "LGBM"}
    lines = [r"% Generated by src/paper_numbers.py from results/metrics.csv (target=revenue, subset=all_days) and",
             r"% results/structural_zeros_metrics.csv (evaluation=published_open_days)",
             r"\begin{table}[t]", r"\centering", r"\setlength{\tabcolsep}{3.5pt}",
             r"\caption{Test-period MASE for daily revenue on all " + str(int(pred_n[0])) + r" target days and on the "
             + str(n_open) + r" days on which the retailer is open. Set A: Model~A (revenue history and calendar); set B: "
             r"Model~B (A plus lagged driver KPIs). Lowest value per column in bold (determined before rounding). $h=28$ is descriptive.}",
             r"\label{tab:mase}", r"\begin{tabular}{llcccccc}", r"\toprule",
             r" & & \multicolumn{3}{c}{All days} & \multicolumn{3}{c}{Open days} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"Model & Set & $h=1$ & $h=7$ & $h=28$ & $h=1$ & $h=7$ & $h=28$ \\", r"\midrule"]
    for m, fs in order:
        cells = []
        for tab in (t, to):
            for h in [1, 7, 28]:
                v = tab.loc[(m, fs), h]
                s = f"{v:.3f}"
                cells.append(r"\textbf{" + s + "}" if v == tab[h].min() else s)
        lines.append(f"{short.get(m, LABEL[m])} & {fs if fs != '-' else '--'} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PAPER / "tab_mase_revenue.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- Table: B vs A for revenue (estimate, post hoc interval, unadjusted p-values, Clark-West)
    cia = xa.set_index(["h", "model"])
    er = eb[eb.target == "revenue"].set_index(["h", "model", "loss"])
    holm_min = float(er.p_holm.min())
    assert abs(holm_min - float(brev.p_holm.min())) < 2e-6, "effect sizes and dm_tests.csv disagree"
    lines = [r"% Generated by src/paper_numbers.py from results/metrics.csv, results/ci_b_minus_a.csv and "
             r"results/effect_sizes_tests.csv",
             r"\begin{table}[t]", r"\centering", r"\setlength{\tabcolsep}{3.5pt}",
             r"\caption{Model~B vs.\ Model~A for daily revenue. $\Delta$: MASE change (B$-$A)/A. 95\% CI (post hoc): "
             r"circular block bootstrap, blocks of "
             + f"{int(cia.at[(1, 'ridge'), 'block_length_days'])} days at $h=1$ and "
             + f"{int(cia.at[(7, 'ridge'), 'block_length_days'])} days at $h=7$, "
             + f"{int(xa.n_resamples.iloc[0]):,}".replace(",", "{,}") + r" resamples. $p_{\mathrm{SE}}$, "
             r"$p_{\mathrm{AE}}$: unadjusted two-sided DM-HLN $p$-values (Holm-adjusted: all $\ge"
             + f"{holm_min:.3f}" + r"$). $p_{\mathrm{CW}}$: unadjusted one-sided Clark--West $p$-value for Ridge "
             r"(post hoc, exploratory); not reported for the tree ensembles, for which the test is not calibrated "
             r"(see text).}",
             r"\label{tab:bva}", r"\begin{tabular}{llrcccc}", r"\toprule",
             r"$h$ & Model & $\Delta$, \% & 95\% CI, \% & $p_{\mathrm{SE}}$ & $p_{\mathrm{AE}}$ & $p_{\mathrm{CW}}$ \\",
             r"\midrule"]
    tshort = {"ridge": "Ridge", "random_forest": "RF", "lightgbm": "LGBM"}
    for h in PAPER_H:
        for m in ml:
            dv = round(float(rel.loc[("revenue", h, m)]), 1)
            r = cia.loc[(h, m)]
            assert abs(float(r.change_pct) - float(rel.loc[("revenue", h, m)])) < 0.01, "CI file and metrics disagree"
            ds = "0.0" if dv == 0 else f"${dv:+.1f}$"
            lines.append(f"{h} & {tshort[m]} & {ds} & $[{r.ci_lo_pct:+.1f},\\ {r.ci_hi_pct:+.1f}]$ & "
                         f"{er.at[(h, m, 'se'), 'p_value']:.3f} & {er.at[(h, m, 'ae'), 'p_value']:.3f} & "
                         + (f"{er.at[(h, m, 'se'), 'cw_p_value']:.3f}" if m == "ridge" else "--") + r" \\")
        if h != PAPER_H[-1]:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PAPER / "tab_b_vs_a.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_colwidth", 60)
    print(out[["key", "value", "source"]].to_string(index=False))


if __name__ == "__main__":
    main()
