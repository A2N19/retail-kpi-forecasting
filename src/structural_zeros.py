"""POST HOC (2026-11-16, after the results were seen): structural zeros and the model ranking.

Specification: protocol.yaml, block post_hoc_2026_11_16.structural_zeros. No existing result file is modified.
Reads results/predictions.csv only; no model is re-estimated.

Known closed day: a target date that is a Saturday or an England & Wales bank holiday
(closed_days.closed_day_mask = Model A calendar features cal_dow_5 OR cal_holiday). A function of the date
only; the actual value of the target day is never used. Zero-revenue days outside this calendar (Easter
Sunday 2011-04-24) count as open days.

Evaluations (all targets, h = 1, 7, 28, all nine configurations; MASE scale unchanged)
  published_all_days     the protocol evaluation (must reproduce results/metrics.csv)
  published_open_days    the published forecasts on the target days that are not known closed days
  published_closed_days  the published forecasts on the known closed days (errors on structural zeros)
  rule_all_days          forecast forced to 0 on known closed days, negative forecasts clipped to 0, all days

Columns worth a note
  contribution_to_all_days_mase  sum of scaled absolute errors of the subset / number of ALL target days; for
                                 published_open_days + published_closed_days it adds up to the published MASE
  rank_mase                      rank among the nine configurations within target x h x evaluation (1 = lowest)

Outputs: results/structural_zeros_metrics.csv, results/structural_zeros_checks.csv
Run from repo root: .venv/Scripts/python.exe src/structural_zeros.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from closed_days import apply_closed_day_rule, closed_day_mask, day_type  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CFG = yaml.safe_load((ROOT / "protocol.yaml").read_text(encoding="utf-8"))
SPEC = CFG["post_hoc_2026_11_16"]["structural_zeros"]
KEYS = ["target", "h", "model", "feature_set"]


def subset_metrics(y: np.ndarray, yhat: np.ndarray, scale: np.ndarray, n_all: int) -> dict:
    """Point metrics on a subset of the target days; WAPE is undefined (NaN) when all actuals are zero."""
    e = y - yhat
    sae = np.abs(e) / scale
    denom = np.abs(y).sum()
    return {"n": len(y), "n_zero_actual": int((y == 0).sum()), "mase": float(sae.mean()),
            "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "wape": float(np.abs(e).sum() / denom) if denom > 0 else np.nan,
            "contribution_to_all_days_mase": float(sae.sum() / n_all)}


def evaluate_all(pred: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration and evaluation. `pred` needs KEYS, date, y, yhat, scale."""
    rows = []
    for k, g in pred.groupby(KEYS, sort=False):
        g = g.sort_values("date")
        y, yhat, scale = (g[c].to_numpy(float) for c in ("y", "yhat", "scale"))
        closed = closed_day_mask(g["date"])
        rule = apply_closed_day_rule(g["date"], yhat)
        n_all = len(g)
        for name, (mask, f) in {"published_all_days": (np.ones(n_all, bool), yhat),
                                "published_open_days": (~closed, yhat),
                                "published_closed_days": (closed, yhat),
                                "rule_all_days": (np.ones(n_all, bool), rule)}.items():
            rows.append({**dict(zip(KEYS, k)), "evaluation": name,
                         **subset_metrics(y[mask], f[mask], scale[mask], n_all)})
    out = pd.DataFrame(rows)
    out["rank_mase"] = out.groupby(["target", "h", "evaluation"])["mase"].rank(method="min").astype(int)
    return out


def main() -> None:
    pred = pd.read_csv(RES / "predictions.csv", parse_dates=["date", "origin"])
    pred = pred[(pred["feature_set"] != "leaky") & pred["target"].isin(SPEC["targets"])
                & pred["h"].isin(SPEC["horizons"])].reset_index(drop=True)
    daily = pd.read_parquet(ROOT / "data" / "processed" / "daily_kpis.parquet")
    checks: list[dict] = []

    def check(key: str, value, description: str) -> None:
        checks.append({"key": key, "value": value, "description": description})

    assert (pred["origin"] == pred["date"] - pd.to_timedelta(pred["h"], unit="D")).all(), "origin must equal date - h"
    met = evaluate_all(pred)

    # ---- the protocol evaluation must reproduce results/metrics.csv
    pub = pd.read_csv(RES / "metrics.csv")
    pub = pub[pub["subset"] == "all_days"]
    chk = met[met["evaluation"] == "published_all_days"].merge(pub, on=KEYS, suffixes=("", "_pub"))
    assert len(chk) == (met["evaluation"] == "published_all_days").sum()
    diff = float(max(np.max(np.abs(chk[c] - chk[c + "_pub"])) for c in ["mase", "mae", "rmse", "wape"]))
    assert diff < 1e-5, f"published_all_days does not reproduce metrics.csv (max diff {diff})"
    check("published_all_days_max_abs_diff_vs_metrics_csv", f"{diff:.2e}", "mase/mae/rmse/wape vs results/metrics.csv")

    # ---- open + closed contributions add up to the published MASE
    parts = (met[met["evaluation"].isin(["published_open_days", "published_closed_days"])]
             .groupby(KEYS)["contribution_to_all_days_mase"].sum())
    full = met[met["evaluation"] == "published_all_days"].set_index(KEYS)["mase"]
    add = float((parts - full).abs().max())
    assert add < 1e-9
    check("open_plus_closed_contribution_equals_published_mase_max_abs_diff", f"{add:.1e}", "decomposition identity")

    # ---- was the closure knowable? evidence from the data before the first forecast origin of each horizon
    test_dates = pd.DatetimeIndex(sorted(pred["date"].unique()))
    closed_test = closed_day_mask(test_dates)
    check("test_n_days", len(test_dates), "target days per horizon")
    check("test_n_known_closed_days", int(closed_test.sum()), "Saturdays and bank holidays among the target days")
    check("test_n_open_days", int((~closed_test).sum()), "target days that are not known closed days")
    for target in SPEC["targets"]:
        y = daily[target].astype(float)
        yt = y.reindex(test_dates).to_numpy()
        check(f"test_n_known_closed_days_zero_{target}", int(((yt == 0) & closed_test).sum()),
              f"known closed target days on which {target} is zero")
        check(f"test_n_open_days_zero_{target}", int(((yt == 0) & ~closed_test).sum()),
              f"open target days on which {target} is zero (not covered by the rule)")
        for h in SPEC["horizons"]:
            first_origin = pred.loc[pred["h"] == h, "origin"].min()
            hist = y.loc[:first_origin]
            dt = day_type(hist.index)
            for t in ["saturday", "bank_holiday"]:
                n, nz = int((dt == t).sum()), int(((dt == t) & (hist.to_numpy() == 0)).sum())
                check(f"pre_origin_h{h}_{target}_{t}_zero_of_total", f"{nz}/{n}",
                      f"days of type {t} up to the first forecast origin ({first_origin.date()}): zero {target} / all")

    # ---- what the rule changes
    for (target, h), g in pred.groupby(["target", "h"]):
        closed = closed_day_mask(g["date"])
        rule = apply_closed_day_rule(g["date"], g["yhat"])
        changed = ~np.isclose(rule, g["yhat"].to_numpy(float))
        check(f"rule_n_forced_to_zero_{target}_h{h}", int((changed & closed).sum()),
              "forecasts changed on known closed days, over the nine configurations")
        check(f"rule_n_negative_clipped_on_open_days_{target}_h{h}", int((changed & ~closed).sum()),
              "negative forecasts clipped on open days, over the nine configurations")

    # ---- rank stability of the configuration with the lowest published MASE
    for (target, h), g in met.groupby(["target", "h"]):
        w = g.pivot(index=["model", "feature_set"], columns="evaluation", values="rank_mase")
        for ev in ["published_all_days", "published_open_days", "rule_all_days"]:
            best = w[ev].idxmin()
            check(f"best_{target}_h{h}_{ev}", f"{best[0]}[{best[1]}]", "configuration with the lowest MASE")
        same = bool((w["published_open_days"] == w["rule_all_days"]).all())
        check(f"open_days_and_rule_rankings_identical_{target}_h{h}", same,
              "the ranking on open days equals the ranking under the rule when no forecast is clipped on open days")

    met.round(6).to_csv(RES / "structural_zeros_metrics.csv", index=False)
    pd.DataFrame(checks).to_csv(RES / "structural_zeros_checks.csv", index=False)

    pd.set_option("display.width", 240, "display.max_rows", 300)
    met["cfg"] = met["model"] + "[" + met["feature_set"] + "]"
    for target in SPEC["targets"]:
        m = met[met["target"] == target]
        print(f"\n{target}: MASE by evaluation")
        print(m.pivot_table(index="cfg", columns=["h", "evaluation"], values="mase", sort=False).round(3).to_string())
        print(f"{target}: rank by evaluation")
        print(m[m.evaluation != "published_closed_days"]
              .pivot_table(index="cfg", columns=["h", "evaluation"], values="rank_mase", sort=False).to_string())
    print("\nchecks")
    print(pd.DataFrame(checks).to_string(index=False))


if __name__ == "__main__":
    main()
