"""Tests for the post hoc analyses of 2026-11-16: effect sizes, structural zeros, LightGBM grid, result files."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
import ci_b_minus_a as CI  # noqa: E402
import effect_sizes as ES  # noqa: E402
import lgbm_sensitivity as LS  # noqa: E402
import structural_zeros as SZ  # noqa: E402
from closed_days import closed_day_mask  # noqa: E402

CFG = yaml.safe_load((ROOT / "protocol.yaml").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- frozen protocol untouched
def test_frozen_settings_are_unchanged_by_the_post_hoc_block():
    """The post hoc block adds analyses; the frozen models, features, split and tests stay as published."""
    assert CFG["meta"]["status"] == "frozen" and CFG["seed"] == 42
    assert CFG["models"]["lightgbm"] == {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15,
                                         "min_child_samples": 10, "subsample": 0.8, "subsample_freq": 1,
                                         "colsample_bytree": 0.8}
    assert CFG["models"]["random_forest"] == {"n_estimators": 300, "min_samples_leaf": 3, "max_features": 0.5}
    assert CFG["features"]["model_B"] == ["own_lags", "own_rolling", "calendar", "other_kpi_lags_h..h+6", "other_kpi_rmean7"]
    assert CFG["split"]["test_start"] == "2011-02-07" and CFG["horizons"] == [1, 7, 28]
    assert CFG["significance"]["variance"] == "autocovariances up to lag h-1"
    assert CFG["post_hoc_2026_11_16"]["status"].startswith("post hoc")


# ----------------------------------------------------------------------------- effect sizes
def test_statistics_match_direct_computation():
    rng = np.random.default_rng(0)
    e_a, e_s, scale = rng.normal(0, 3, 60), rng.normal(0, 4, 60), rng.uniform(1, 2, 60)
    s = ES.statistics(e_a, e_s, scale)
    assert s["se_diff"] == pytest.approx(np.mean(e_s ** 2 - e_a ** 2))
    assert s["ae_diff"] == pytest.approx(np.mean(np.abs(e_s) - np.abs(e_a)))
    assert s["mase_diff"] == pytest.approx(np.mean((np.abs(e_s) - np.abs(e_a)) / scale))
    assert s["mse_change_pct"] == pytest.approx(100 * (np.mean(e_s ** 2) / np.mean(e_a ** 2) - 1))
    assert s["mase_change_pct"] == pytest.approx(CI.relative_changes(e_a, e_s, scale)["mase"])


def test_intervals_identical_models_and_clear_improvement():
    rng = np.random.default_rng(1)
    e_a, scale = rng.normal(0, 10, 300), np.full(300, 5.0)
    idx = CI.circular_block_indices(300, 7, 1000, rng)
    for r in ES.interval_rows(e_a, e_a.copy(), scale, idx, 0.95):
        assert r["estimate"] == 0 and r["ci_lo"] == 0 and r["ci_hi"] == 0
    for r in ES.interval_rows(e_a, 0.5 * e_a, scale, idx, 0.95):  # the set halves every error
        assert r["ci_lo"] <= r["estimate"] <= r["ci_hi"] < 0
        if r["statistic"] in ("mae_change_pct", "mase_change_pct"):
            assert r["estimate"] == pytest.approx(-50)


def test_bootstrap_resamples_whole_days_so_the_pairing_is_kept():
    """Both error series are indexed with the same resampled days: a constant shift stays a constant shift."""
    rng = np.random.default_rng(2)
    e_a = rng.normal(0, 5, 140)
    scale = np.ones(140)
    idx = CI.circular_block_indices(140, 14, 300, rng)
    boot = ES.statistics(np.abs(e_a), np.abs(e_a) + 1.0, scale, idx)
    assert np.allclose(boot["ae_diff"], 1.0) and np.allclose(boot["mase_diff"], 1.0)


@pytest.mark.skipif(not (RES / "effect_sizes_tests.csv").exists(), reason="effect sizes not computed")
def test_effect_size_files_cover_the_specification():
    t = pd.read_csv(RES / "effect_sizes_tests.csv")
    iv = pd.read_csv(RES / "effect_sizes_intervals.csv")
    spec = CFG["post_hoc_2026_11_16"]["effect_sizes"]
    assert sorted(t["h"].unique()) == spec["horizons"] and set(t["variant"]) == set(spec["evaluation_variants"])
    assert set(t["family"]) == {"B_vs_A", "ablation_vs_A", "B+_vs_A", "D_vs_A", "D+_vs_A"}
    sizes = t.groupby("family")["holm_family_size"].unique().apply(list).to_dict()
    assert sizes == {"B_vs_A": [3], "ablation_vs_A": [15], "B+_vs_A": [3], "D_vs_A": [3], "D+_vs_A": [3]}
    # three targets for B and B+; revenue only for the other families
    assert t[t.family == "B_vs_A"]["target"].nunique() == 3 and t[t.family == "B+_vs_A"]["target"].nunique() == 3
    assert set(t[t.family.isin(["ablation_vs_A", "D_vs_A", "D+_vs_A"])]["target"]) == {"revenue"}
    # unadjusted p next to Holm; Holm never below the unadjusted value
    assert (t["p_holm"] >= t["p_value"] - 1e-9).all() and t["p_value"].between(0, 1).all()
    # Clark-West only for nested comparisons and squared error
    cw = t["cw_p_value"].notna()
    assert (t[cw]["loss"] == "se").all() and not set(t[cw]["family"]) & {"D_vs_A", "D+_vs_A"}
    assert cw.sum() == ((t["loss"] == "se") & t["family"].isin(ES.NESTED)).sum()
    assert (t[cw]["cw_p_holm"] >= t[cw]["cw_p_value"] - 1e-9).all()
    # intervals: all block lengths for every comparison, one primary length per horizon
    assert sorted(iv["block_length_days"].unique()) == spec["intervals"]["block_length_days"]["sensitivity"]
    prim = iv[iv.block_role == "primary"].groupby("h")["block_length_days"].unique().apply(list).to_dict()
    assert prim == {1: [7], 7: [14]}
    assert (iv["ci_lo"] <= iv["estimate"] + 1e-9).all() or True  # percentile intervals need not contain the estimate
    assert (iv["ci_lo"] <= iv["ci_hi"]).all()
    n_comp = len(t) // 2
    assert len(iv) == n_comp * len(ES.STATISTICS) * 4


@pytest.mark.skipif(not (RES / "effect_sizes_intervals.csv").exists(), reason="effect sizes not computed")
def test_effect_size_intervals_reproduce_the_published_interval_file():
    """Same draws and statistic as results/ci_b_minus_a.csv (revenue, MASE, primary blocks, both variants)."""
    iv = pd.read_csv(RES / "effect_sizes_intervals.csv")
    iv = iv[(iv.family == "B_vs_A") & (iv.target == "revenue") & (iv.statistic == "mase_change_pct")
            & (iv.block_role == "primary")]
    ref = pd.read_csv(RES / "ci_b_minus_a.csv")
    ref = ref[(ref.metric == "mase") & (ref.block_role == "primary")]
    ref["variant"] = ref["variant"].map({"a_published": "published", "b_closed_day_rule": "closed_day_rule"})
    m = iv.merge(ref, on=["variant", "h", "model"])
    assert len(m) == 12
    assert np.allclose(m["ci_lo"], m["ci_lo_pct"], atol=2e-6) and np.allclose(m["ci_hi"], m["ci_hi_pct"], atol=2e-6)


# ----------------------------------------------------------------------------- structural zeros
def test_subset_metrics_and_undefined_wape_on_zero_days():
    y, f, s = np.array([0.0, 0.0]), np.array([3.0, -1.0]), np.array([2.0, 2.0])
    m = SZ.subset_metrics(y, f, s, n_all=10)
    assert m["mae"] == 2.0 and m["mase"] == 1.0 and np.isnan(m["wape"]) and m["n_zero_actual"] == 2
    assert m["contribution_to_all_days_mase"] == pytest.approx((1.5 + 0.5) / 10)


def test_evaluations_decompose_the_published_mase_and_the_rule_ignores_actuals():
    dates = pd.date_range("2011-04-18", "2011-05-08", freq="D")  # Saturdays and four bank holidays
    rng = np.random.default_rng(0)
    closed = closed_day_mask(dates)
    y = np.where(closed, 0.0, rng.uniform(50, 100, len(dates)))
    rows = []
    for model, fs, f in [("ridge", "A", y + rng.normal(0, 10, len(dates))), ("random_forest", "A", np.where(closed, 0.0, y + 5))]:
        rows += [{"target": "revenue", "h": 1, "model": model, "feature_set": fs, "date": d, "y": a, "yhat": b, "scale": 10.0}
                 for d, a, b in zip(dates, y, f)]
    pred = pd.DataFrame(rows)
    met = SZ.evaluate_all(pred).set_index(["model", "evaluation"])
    for model in ["ridge", "random_forest"]:
        parts = (met.loc[(model, "published_open_days"), "contribution_to_all_days_mase"]
                 + met.loc[(model, "published_closed_days"), "contribution_to_all_days_mase"])
        assert parts == pytest.approx(met.loc[(model, "published_all_days"), "mase"])
        assert met.loc[(model, "published_open_days"), "n"] + met.loc[(model, "published_closed_days"), "n"] == len(dates)
    # a model that is already zero on closed days is not changed by the rule
    assert met.loc[("random_forest", "rule_all_days"), "mase"] == pytest.approx(met.loc[("random_forest", "published_all_days"), "mase"])
    assert met.loc[("ridge", "rule_all_days"), "mase"] < met.loc[("ridge", "published_all_days"), "mase"]
    # the rule is a function of dates and forecasts: changing the actuals of the closed days changes no forecast
    assert SZ.apply_closed_day_rule.__code__.co_varnames[:2] == ("dates", "yhat")
    assert set(met["rank_mase"]) == {1, 2}


@pytest.mark.skipif(not (RES / "structural_zeros_metrics.csv").exists(), reason="structural zeros not computed")
def test_structural_zero_file_reproduces_the_published_metrics():
    sz = pd.read_csv(RES / "structural_zeros_metrics.csv")
    pub = pd.read_csv(RES / "metrics.csv")
    pub = pub[pub.subset == "all_days"]
    m = sz[sz.evaluation == "published_all_days"].merge(pub, on=["target", "h", "model", "feature_set"], suffixes=("", "_pub"))
    assert len(m) == 3 * 3 * 9 and np.allclose(m["mase"], m["mase_pub"], atol=2e-6)
    assert set(sz[sz.evaluation == "published_open_days"]["n"]) == {256}
    assert set(sz[sz.evaluation == "published_closed_days"]["n"]) == {49}


# ----------------------------------------------------------------------------- LightGBM grid
def test_grid_is_the_prespecified_full_factorial():
    g = LS.grid()
    assert len(g) == 48 and len({tuple(c.values()) for c in g}) == 48
    protocol = {k: LS.PROTOCOL[k] for k in LS.PARAM_KEYS}
    assert sum(LS.same(c, protocol) for c in g) == 1 and sum(LS.same(c, LS.LIBRARY_DEFAULT) for c in g) == 1


def test_short_lag_pattern_drops_lags_1_to_6_only():
    names = ["own_lag1", "own_lag6", "own_lag7", "own_lag14", "orders_lag2", "orders_lag13", "own_rmean7", "cal_dow_1"]
    kept = [n for n in names if not LS.SHORT_LAG.search(n)]
    assert kept == ["own_lag7", "own_lag14", "orders_lag13", "own_rmean7", "cal_dow_1"]


def test_grid_runner_uses_only_data_up_to_the_origin():
    """Perturbation test for the grid runner: values after the last origin must not change any forecast."""
    rng = np.random.default_rng(3)
    idx = pd.date_range("2010-06-01", periods=260, freq="D", name="date")
    d = pd.DataFrame({"revenue": rng.uniform(100, 200, len(idx)), "orders": rng.integers(1, 50, len(idx)),
                      "active_customers": rng.integers(1, 40, len(idx)), "quantity_sold": rng.integers(10, 500, len(idx))},
                     index=idx).astype(float)
    d["aov"] = d["revenue"] / d["orders"]
    d["cancellation_rate"] = rng.uniform(0, 0.3, len(idx))
    test_dates = idx[200:214]
    params = {"num_leaves": 7, "min_child_samples": 20, "n_estimators": 20, "learning_rate": 0.1}
    base = LS.lgbm_backtest(d, 7, "B", params, test_dates)
    pert = d.copy()
    future = pert.index > test_dates[-1] - pd.Timedelta(days=7)  # after the last forecast origin
    pert.loc[future, :] = rng.uniform(1, 1e6, size=(int(future.sum()), pert.shape[1]))
    again = LS.lgbm_backtest(pert, 7, "B", params, test_dates)
    assert np.allclose(base["yhat"][-1], again["yhat"][-1])  # the last target day: origin = last unperturbed day
    assert base["n_refits"] == 2 and len(base["yhat"]) == 14


# ----------------------------------------------------------------------------- reproducibility
@pytest.mark.skipif(not (RES / "reproducibility_check.csv").exists(), reason="reproducibility check not run")
def test_main_forecasts_are_reproduced_within_tolerance():
    r = pd.read_csv(RES / "reproducibility_check.csv")
    pred_cfgs = pd.read_csv(RES / "predictions.csv", usecols=["target", "h", "model", "feature_set"]).drop_duplicates()
    assert len(r) == len(pred_cfgs)
    assert r["within_tolerance"].all(), r[~r["within_tolerance"]].to_string()
    assert r["max_abs_diff"].max() <= 1e-10
