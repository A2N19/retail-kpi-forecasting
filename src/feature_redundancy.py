"""POST HOC (2026-11-12, after the results were seen): linear redundancy of the lagged driver KPIs.

Specification: protocol.yaml, block post_hoc_2026_11_12.feature_redundancy. DESCRIPTIVE ONLY: no significance
tests, no p-values; no model of the backtest is re-estimated and no existing result file is modified.

Question: how much of each lagged driver feature that Model B adds (orders, active customers, AOV and
cancellation rate at lags h..h+6) is linearly explained by the Model A features of the same row (revenue
lags, rolling statistics, calendar)?

Rows: trading days only. A row (target date T) is used for the feature `<kpi>_lag<L>` if the day the value
comes from, T - L, has at least one non-cancelled order. Closed days are excluded because all KPIs are zero
on them, which would inflate the fit.

Three R2 values per feature (they must not be confused):
  r2_in_sample_all_trading_days  fitted and evaluated on all eligible rows (optimistic: about 35 regressors)
  r2_in_sample_pre_test          fitted and evaluated on eligible rows with T before the test period
  r2_out_of_sample_test_period   the pre-test fit evaluated on the test period (chronological split)

The 7-day rolling means of the drivers are omitted: each equals the average of the seven lag features.

Output: results/feature_redundancy.csv
Run from repo root: .venv/Scripts/python.exe src/feature_redundancy.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import feature_columns, finite_rows, make_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CFG = yaml.safe_load((ROOT / "protocol.yaml").read_text(encoding="utf-8"))
SPEC = CFG["post_hoc_2026_11_12"]["feature_redundancy"]
TARGET = SPEC["target"]


def driver_lag_columns(FA: pd.DataFrame, FB: pd.DataFrame) -> list[str]:
    """Lag features that Model B adds to Model A (the rolling means are averages of these lags)."""
    return [c for c in FB.columns if c not in FA.columns and "_lag" in c]


def linear_r2(X_fit: np.ndarray, y_fit: np.ndarray, X_eval: np.ndarray, y_eval: np.ndarray) -> float:
    """R2 on (X_eval, y_eval) of an OLS fit on (X_fit, y_fit); the scaler is fitted on the fit rows only."""
    model = make_pipeline(StandardScaler(), LinearRegression()).fit(X_fit, y_fit)
    return float(r2_score(y_eval, model.predict(X_eval)))


def redundancy_table(daily: pd.DataFrame, h: int, test_start: pd.Timestamp, test_end: pd.Timestamp) -> pd.DataFrame:
    FA = make_features(daily, TARGET, h, "A")
    FB = make_features(daily, TARGET, h, "B")
    a_cols = feature_columns(FA)
    complete = finite_rows(FB) & (FB.index <= test_end)
    trading = daily["is_trading_day"].astype(bool)
    X = FA[a_cols].to_numpy(float)
    rows = []
    for col in driver_lag_columns(FA, FB):
        kpi, lag = col.rsplit("_lag", 1)
        lag = int(lag)
        source_is_trading = trading.shift(lag, fill_value=False)  # indexed by T: is T - lag a trading day?
        ok = (complete & source_is_trading).to_numpy()
        pre = ok & (FB.index < test_start)
        test = ok & (FB.index >= test_start)
        y = FB[col].to_numpy(float)
        rows.append({
            "target": TARGET, "h": h, "driver_kpi": kpi, "lag_days": lag, "feature": col,
            "n_regressors_model_A": len(a_cols),
            "n_trading_days_all": int(ok.sum()),
            "r2_in_sample_all_trading_days": linear_r2(X[ok], y[ok], X[ok], y[ok]),
            "n_trading_days_pre_test": int(pre.sum()),
            "r2_in_sample_pre_test": linear_r2(X[pre], y[pre], X[pre], y[pre]),
            "n_trading_days_test_period": int(test.sum()),
            "r2_out_of_sample_test_period": linear_r2(X[pre], y[pre], X[test], y[test]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    daily = pd.read_parquet(ROOT / "data" / "processed" / "daily_kpis.parquet")
    test_start, test_end = pd.Timestamp(CFG["split"]["test_start"]), pd.Timestamp(CFG["split"]["test_end"])
    out = pd.concat([redundancy_table(daily, int(h), test_start, test_end) for h in SPEC["horizons"]],
                    ignore_index=True)
    out.round(4).to_csv(RES / "feature_redundancy.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    print(out.round(3).to_string(index=False))
    r2 = ["r2_in_sample_all_trading_days", "r2_in_sample_pre_test", "r2_out_of_sample_test_period"]
    print("\nRange over the seven lags (min, max), by horizon and driver KPI:")
    print(out.groupby(["h", "driver_kpi"], sort=False)[r2].agg(["min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
