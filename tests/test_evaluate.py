"""Unit tests for metrics, DM-HLN and Holm adjustment."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import clark_west, dm_hln, holm, mase_scale, point_metrics  # noqa: E402


def test_mase_scale_manual():
    y = np.array([1, 2, 3, 4, 5, 6, 7, 3, 2, 3, 4, 5, 6, 9], float)
    assert mase_scale(y, 7) == pytest.approx(np.mean(np.abs(y[7:] - y[:7])))


def test_point_metrics():
    y, f = np.array([10.0, 20.0]), np.array([12.0, 17.0])
    r = point_metrics(y, f, np.array([2.0, 2.0]))
    assert r["mae"] == 2.5 and r["mase"] == 1.25
    assert r["rmse"] == pytest.approx(np.sqrt((4 + 9) / 2))
    assert r["wape"] == pytest.approx(5 / 30)


def test_dm_identical_errors_not_significant():
    e = np.random.default_rng(0).normal(size=200)
    r = dm_hln(e, e.copy(), 7)
    assert r["p_value"] == 1.0 and r["dm_hln"] == 0.0


def test_dm_detects_clear_difference_and_sign():
    rng = np.random.default_rng(0)
    e_good, e_bad = rng.normal(0, 1, 300), rng.normal(0, 2, 300)
    r = dm_hln(e_good, e_bad, 1)
    assert r["mean_loss_diff"] < 0 and r["p_value"] < 0.001


def test_hln_correction_shrinks_statistic():
    rng = np.random.default_rng(3)
    e1, e2 = rng.normal(0, 1, 60), rng.normal(0, 1.3, 60)
    d = e1 ** 2 - e2 ** 2
    raw = d.mean() / np.sqrt(np.var(d) / len(d))
    assert abs(dm_hln(e1, e2, 1)["dm_hln"]) < abs(raw)


def test_kernels_equal_for_h1_and_bartlett_positive():
    rng = np.random.default_rng(5)
    e1, e2 = rng.normal(0, 1, 120), rng.normal(0, 1.2, 120)
    assert dm_hln(e1, e2, 1)["dm_hln"] == pytest.approx(dm_hln(e1, e2, 1, kernel="bartlett")["dm_hln"])
    # strongly negatively autocorrelated loss differential: rectangular variance collapses, Bartlett does not
    d = np.tile([3.0, -2.0], 60)
    e1 = np.sqrt(np.clip(d, 0, None)); e2 = np.sqrt(np.clip(-d, 0, None))
    assert np.isfinite(dm_hln(e1, e2, 10, kernel="bartlett")["dm_hln"])


def test_negative_variance_fallback_is_flagged_and_counted():
    import evaluate
    d = np.tile([1.0, -1.0], 100)  # alternating loss differential: rectangular variance < 0 at h=2
    e1, e2 = np.sqrt(np.clip(d, 0, None)), np.sqrt(np.clip(-d, 0, None))
    before = evaluate.FALLBACK_COUNTER["fallback_gamma0"]
    r = dm_hln(e1, e2, 2)
    assert r["variance_status"] == "fallback_gamma0"
    assert evaluate.FALLBACK_COUNTER["fallback_gamma0"] == before + 1
    assert dm_hln(e1, e2, 1)["variance_status"] == "ok"


def test_holm():
    p = pd.Series([0.01, 0.04, 0.03, 0.005])
    adj = holm(p)
    assert adj.tolist() == pytest.approx([0.03, 0.06, 0.06, 0.02])


# ----------------------------------------------------------------------------- Clark-West (post hoc, 2026-11-16)
def _nested_forecasts(beta: float, n: int = 400, seed: int = 0):
    """One-step forecasts of y = beta * x + noise from a null model (0) and from a model that estimates beta."""
    rng = np.random.default_rng(seed)
    x, eps = rng.normal(size=n + 200), rng.normal(size=n + 200)
    y = beta * x + eps
    f_small, f_large = np.zeros(n), np.empty(n)
    for i in range(n):
        t = 200 + i
        b = np.dot(x[:t], y[:t]) / np.dot(x[:t], x[:t])  # expanding-window OLS
        f_large[i] = b * x[t]
    return y[200:], f_small, f_large


def test_clark_west_statistic_matches_manual_formula_at_h1():
    y, f1, f2 = _nested_forecasts(0.3)
    r = clark_west(y, f1, f2, 1)
    f = (y - f1) ** 2 - ((y - f2) ** 2 - (f1 - f2) ** 2)
    n = len(f)
    raw = f.mean() / np.sqrt(np.var(f) / n)
    assert r["cw_mean_f"] == pytest.approx(f.mean())
    assert r["cw_stat"] == pytest.approx(raw * np.sqrt((n - 1) / n))  # HLN factor at h = 1
    assert r["cw_adjustment"] == pytest.approx(np.mean((f1 - f2) ** 2))
    assert r["mspe_small"] == pytest.approx(np.mean((y - f1) ** 2))


def test_clark_west_detects_predictive_content_and_is_one_sided():
    y, f1, f2 = _nested_forecasts(0.5)
    r = clark_west(y, f1, f2, 1)
    assert r["cw_stat"] > 3 and r["cw_p_value"] < 0.001 and r["cw_p_value_normal"] < 0.001
    worse = clark_west(y, f1, -f2, 1)  # larger model with the wrong sign: strong evidence, wrong direction
    assert worse["cw_stat"] < 0 and worse["cw_p_value"] > 0.5  # a one-sided test cannot reject here


def test_clark_west_adjustment_makes_it_less_conservative_than_dm_under_the_null():
    """Under H0 (beta = 0) the larger model has the larger MSPE; the adjusted mean is above the raw difference."""
    y, f1, f2 = _nested_forecasts(0.0, seed=3)
    r = clark_west(y, f1, f2, 1)
    assert r["mspe_large"] > r["mspe_small"]
    assert r["cw_mean_f"] == pytest.approx(r["mspe_small"] - r["mspe_large"] + r["cw_adjustment"])
    assert r["cw_mean_f"] > r["mspe_small"] - r["mspe_large"]


def test_clark_west_identical_forecasts():
    y, f1, _ = _nested_forecasts(0.2)
    r = clark_west(y, f1, f1.copy(), 7)
    assert r["cw_stat"] == 0.0 and r["cw_p_value"] == 1.0 and r["cw_variance_status"] == "zero_variance"


def test_clark_west_uses_the_protocol_variance():
    """Same autocovariance truncation (lags up to h-1, equal weights) as dm_hln."""
    y, f1, f2 = _nested_forecasts(0.3, seed=5)
    h = 7
    f = (y - f1) ** 2 - ((y - f2) ** 2 - (f1 - f2) ** 2)
    n = len(f)
    fc = f - f.mean()
    gamma = [np.dot(fc[k:], fc[:n - k]) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    expected = f.mean() / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    assert clark_west(y, f1, f2, h)["cw_stat"] == pytest.approx(expected)
