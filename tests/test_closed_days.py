"""Tests for the post hoc closed-day sensitivity analysis (src/closed_days.py): rule and leakage."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import closed_days as CD  # noqa: E402
from features import UK_BANK_HOLIDAYS, calendar_features  # noqa: E402

DATES = pd.date_range("2011-04-18", "2011-05-08", freq="D")  # contains Saturdays and four bank holidays


def test_closed_calendar_equals_model_a_calendar_features():
    """The rule uses exactly the calendar information that Model A already receives."""
    idx = pd.date_range("2009-12-01", "2011-12-08", freq="D")
    cal = calendar_features(idx)
    expected = ((cal["cal_dow_5"] == 1) | (cal["cal_holiday"] == 1)).to_numpy()
    assert np.array_equal(CD.closed_day_mask(idx), expected)


def test_day_type_is_calendar_defined():
    dt = pd.Series(CD.day_type(DATES), index=DATES)
    assert dt["2011-04-22"] == "bank_holiday" and dt["2011-04-23"] == "saturday"
    assert dt["2011-04-24"] == "trading"  # Easter Sunday: zero revenue, but not a known closed day
    assert (dt == "bank_holiday").sum() == DATES.isin(UK_BANK_HOLIDAYS).sum() == 4
    assert (dt == "saturday").sum() == 3


def test_rule_zeroes_closed_days_and_clips_negatives_only():
    yhat = np.linspace(-500.0, 1500.0, len(DATES))
    out = CD.apply_closed_day_rule(DATES, yhat)
    closed = CD.closed_day_mask(DATES)
    assert (out[closed] == 0).all() and (out >= 0).all()
    untouched = ~closed & (yhat >= 0)
    assert np.array_equal(out[untouched], yhat[untouched])
    assert yhat.min() < 0  # the input array is not modified in place


def test_rule_is_a_function_of_dates_and_forecasts_only():
    """Leakage: the rule takes target dates and forecasts; the actuals are not an input."""
    code = CD.apply_closed_day_rule.__code__
    assert code.co_argcount == 2 and code.co_varnames[:2] == ("dates", "yhat")
    assert CD.closed_day_mask.__code__.co_argcount == 1


def test_sarima_variants_use_only_data_up_to_the_origin():
    """Perturbation test: overwriting every value after the origin must not change any forecast."""
    rng = np.random.default_rng(1)
    idx = pd.date_range("2010-08-02", periods=154, freq="D")
    y = pd.Series(1000 + 300 * np.sin(2 * np.pi * idx.day_of_week / 7) + rng.normal(0, 50, len(idx)), index=idx)
    y[CD.closed_day_mask(idx)] = 0.0
    origin = idx[125]
    pert = y.copy()
    pert.loc[pert.index > origin] = rng.uniform(1, 1e6, int((pert.index > origin).sum()))
    f1 = CD.sarima_forecasts(y, origin, 7, (1, 0, 1), (0, 1, 1, 7))
    f2 = CD.sarima_forecasts(pert, origin, 7, (1, 0, 1), (0, 1, 1, 7))
    assert set(f1) == {"sarima", "sarima_cal_missing", "sarimax_holiday_exog"}
    for name in f1:
        assert np.all(np.isfinite(f1[name][0])) and len(f1[name][0]) == 7
        assert np.array_equal(f1[name][0], f2[name][0]), name


def test_no_saturday_check_subsets_and_bank_holiday_share():
    """Subsets drop the intended days; an ETS error confined to bank holidays is attributed to them."""
    rng = np.random.default_rng(2)
    dates = pd.date_range("2011-04-04", "2011-06-12", freq="D")  # 70 days, 10 Saturdays, 5 bank holidays
    holiday = dates.isin(UK_BANK_HOLIDAYS)
    uncovered = pd.DatetimeIndex(["2011-04-24"])
    rows = []
    for model, fs in [("ets", "-")] + [(m, f) for m in CD.ML for f in "AB"]:
        e = rng.normal(0, 10, len(dates))
        if model == "ets":
            e = np.where(holiday, 1000.0, e)  # large ETS errors on bank holidays only
        rows += [{"h": 1, "model": model, "feature_set": fs, "date": d, "y": 0.0, "yhat": -x} for d, x in zip(dates, e)]
    out = CD.no_saturday_check(pd.DataFrame(rows), uncovered)
    n = out.groupby("subset")["n"].first()
    assert n["no_saturdays"] == 60 and n["no_saturdays_no_bank_holidays"] == 55
    assert n["no_saturdays_no_uncovered_zero_days"] == 59
    share = out.set_index(["subset", "model_1"])["share_of_summed_loss_diff_on_bank_holidays_pct"]
    assert (share["no_saturdays"] > 90).all() and (share["no_saturdays_no_bank_holidays"] == 0).all()
    assert (out.groupby("subset").size() == 6).all() and (out["p_holm"] >= out["p_value"]).all()
