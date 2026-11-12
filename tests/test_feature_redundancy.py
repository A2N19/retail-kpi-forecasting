"""Tests for the descriptive feature-redundancy table (src/feature_redundancy.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import feature_redundancy as FR  # noqa: E402
from features import make_features  # noqa: E402


def synthetic_daily(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2010-01-01", periods=n, freq="D", name="date")
    trading = idx.day_of_week != 5
    orders = np.where(trading, rng.integers(50, 150, n), 0)
    aov = np.where(trading, rng.uniform(300, 500, n), np.nan)
    return pd.DataFrame({
        "revenue": np.where(trading, orders * np.nan_to_num(aov), 0.0), "orders": orders,
        "active_customers": np.where(trading, (orders * 0.8).astype(int), 0), "aov": aov,
        "cancellation_rate": np.where(trading, rng.uniform(0, 0.2, n), np.nan), "is_trading_day": trading,
    }, index=idx)


def test_dependent_variables_are_the_driver_lags_that_model_b_adds():
    daily = synthetic_daily()
    for h in (1, 7):
        FA, FB = make_features(daily, "revenue", h, "A"), make_features(daily, "revenue", h, "B")
        cols = FR.driver_lag_columns(FA, FB)
        expected = {f"{k}_lag{L}" for k in ("orders", "active_customers", "aov", "cancellation_rate")
                    for L in range(h, h + 7)}
        assert set(cols) == expected and not set(cols) & set(FA.columns)


def test_linear_r2_is_one_for_an_exact_linear_function_and_low_for_noise():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 5))
    y = X @ np.array([1.0, -2.0, 0.5, 0.0, 3.0]) + 4.0
    assert FR.linear_r2(X[:200], y[:200], X[200:], y[200:]) == pytest.approx(1.0)
    noise = rng.normal(size=300)
    assert FR.linear_r2(X[:200], noise[:200], X[200:], noise[200:]) < 0.1


def test_rows_are_trading_days_at_the_source_date_and_the_split_is_chronological():
    daily = synthetic_daily()
    test_start, test_end = pd.Timestamp("2010-10-01"), daily.index[-1]
    tab = FR.redundancy_table(daily, 1, test_start, test_end)
    assert len(tab) == 28 and (tab["n_trading_days_all"]
                               == tab["n_trading_days_pre_test"] + tab["n_trading_days_test_period"]).all()
    # no Saturday contributes a dependent value: at most 6 of 7 rows of the complete-feature period are used
    n_complete = len(daily) - 29  # the longest Model A feature (28-day rolling window shifted by 1) needs 29 days
    assert tab["n_trading_days_all"].max() <= np.ceil(n_complete * 6 / 7) + 1
    # revenue = orders x AOV on the same day, and revenue at that lag is a Model A feature
    assert tab.loc[tab["driver_kpi"] == "orders", "r2_in_sample_all_trading_days"].min() > \
        tab.loc[tab["driver_kpi"] == "cancellation_rate", "r2_in_sample_all_trading_days"].max()
