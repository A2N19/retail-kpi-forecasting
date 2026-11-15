"""POST HOC (2026-11-16, after the results were seen): effect sizes for every set-vs-A comparison.

Specification: protocol.yaml, block post_hoc_2026_11_16.effect_sizes. No existing result file is modified and
no model is estimated here: the module reads results/predictions.csv, results/predictions_ablation.csv and
results/predictions_posthoc_sets.csv.

Comparisons (per ML model, h = 1 and 7; the model with the added features is always compared with Model A)
  B_vs_A         Model B vs A, three targets (the protocol comparison)
  ablation_vs_A  A + one driver group vs A, and B vs A, revenue (Holm family of 15, as in src/ablation.py)
  B+_vs_A        symmetric driver features, three targets
  D_vs_A, D+_vs_A  driver features without the target's own history, revenue (not nested)

Evaluation variants: `published` (forecasts as stored) and `closed_day_rule` (forecast 0 on Saturdays and
bank holidays, negative forecasts clipped; closed_days.apply_closed_day_rule).

results/effect_sizes_tests.csv      one row per comparison and loss (se, ae): mean losses, DM-HLN statistic,
                                    UNADJUSTED two-sided p-value and Holm-adjusted p-value; for nested
                                    comparisons the one-sided Clark-West test on the `se` rows
results/effect_sizes_intervals.csv  circular block-bootstrap 95% intervals of the mean loss differentials
                                    (se_diff, ae_diff, mase_diff) and of the relative changes in percent
                                    (mse_change_pct, mae_change_pct, mase_change_pct), for block lengths of
                                    7, 14, 21 and 28 days; block_role marks the primary length (7 days at
                                    h = 1, 14 days at h = 7). Negative = the set with added features is better.

Reading of an interval: an improvement larger than -ci_lo is excluded at the 95% level, smaller ones are not.
mde80 = q_0.975(eps) + q_0.80(eps) with eps = bootstrap statistic minus sample statistic: the true improvement
that the two-sided 95% interval would detect with probability 0.80 under a location shift (design
sensitivity, as in src/ci_b_minus_a.py; approximate).

Run from repo root (after src/posthoc_feature_sets.py): .venv/Scripts/python.exe src/effect_sizes.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_b_minus_a import circular_block_indices  # noqa: E402
from closed_days import apply_closed_day_rule  # noqa: E402
from evaluate import clark_west, dm_hln, holm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CFG = yaml.safe_load((ROOT / "protocol.yaml").read_text(encoding="utf-8"))
SPEC = CFG["post_hoc_2026_11_16"]["effect_sizes"]
ML = ["ridge", "random_forest", "lightgbm"]
NESTED = {"B_vs_A", "ablation_vs_A", "B+_vs_A"}  # Model A features are a subset of the compared set
STATISTICS = ["se_diff", "ae_diff", "mase_diff", "mse_change_pct", "mae_change_pct", "mase_change_pct"]
KEYS = ["variant", "target", "h", "family", "model", "feature_set"]


def statistics(e_a: np.ndarray, e_s: np.ndarray, scale: np.ndarray, idx: np.ndarray | None = None) -> dict:
    """The six statistics on the sample (idx None) or for every bootstrap resample (rows of idx)."""
    def mean(x):
        return (x if idx is None else x[idx]).mean(axis=-1)

    mse_a, mse_s = mean(e_a ** 2), mean(e_s ** 2)
    mae_a, mae_s = mean(np.abs(e_a)), mean(np.abs(e_s))
    mase_a, mase_s = mean(np.abs(e_a) / scale), mean(np.abs(e_s) / scale)
    return {"se_diff": mse_s - mse_a, "ae_diff": mae_s - mae_a, "mase_diff": mase_s - mase_a,
            "mse_change_pct": 100 * (mse_s / mse_a - 1), "mae_change_pct": 100 * (mae_s / mae_a - 1),
            "mase_change_pct": 100 * (mase_s / mase_a - 1)}


def interval_rows(e_a: np.ndarray, e_s: np.ndarray, scale: np.ndarray, idx: np.ndarray, level: float) -> list[dict]:
    """Point estimate, percentile interval, bootstrap SE and design sensitivity for each statistic."""
    alpha = 1 - level
    point, boot = statistics(e_a, e_s, scale), statistics(e_a, e_s, scale, idx)
    rows = []
    for s in STATISTICS:
        lo, hi = np.quantile(boot[s], [alpha / 2, 1 - alpha / 2])
        eps = boot[s] - point[s]
        rows.append({"statistic": s, "estimate": float(point[s]), "ci_lo": float(lo), "ci_hi": float(hi),
                     "boot_se": float(boot[s].std(ddof=1)),
                     "mde80": float(np.quantile(eps, 1 - alpha / 2) + np.quantile(eps, 0.80))})
    return rows


def load_pairs() -> pd.DataFrame:
    """Long frame: one row per (target, h, family, model, feature_set, date) with y, scale, yhat_A, yhat_set."""
    cols = ["target", "h", "model", "feature_set", "date", "y", "yhat", "scale"]
    main = pd.read_csv(RES / "predictions.csv", parse_dates=["date"])[cols]
    abl = pd.read_csv(RES / "predictions_ablation.csv", parse_dates=["date"])[cols]
    post = pd.read_csv(RES / "predictions_posthoc_sets.csv", parse_dates=["date"])[cols]
    key = ["target", "h", "model", "date"]

    def pair(sets: pd.DataFrame, base: pd.DataFrame, family: str) -> pd.DataFrame:
        a = base[base["feature_set"] == "A"][key + ["y", "scale", "yhat"]].rename(columns={"yhat": "yhat_A"})
        s = sets[key + ["feature_set", "yhat"]].rename(columns={"yhat": "yhat_set"})
        out = s.merge(a, on=key, how="left", validate="many_to_one")
        assert out["yhat_A"].notna().all(), f"{family}: no Model A forecast for some rows"
        return out.assign(family=family)

    main_ml = main[main["model"].isin(ML)]
    frames = [pair(main_ml[main_ml["feature_set"] == "B"], main_ml, "B_vs_A"),
              pair(abl[abl["feature_set"] != "A"], abl, "ablation_vs_A")]  # the ablation file has its own A
    for fs in ["B+", "D", "D+"]:
        frames.append(pair(post[post["feature_set"] == fs], main_ml, f"{fs}_vs_A"))
    out = pd.concat(frames, ignore_index=True)
    return out[out["h"].isin(SPEC["horizons"])].reset_index(drop=True)


def main() -> None:
    t0 = time.time()
    pairs = load_pairs()
    it = SPEC["intervals"]
    seed, n_res, level = int(it["seed"]), int(it["n_resamples"]), float(it["confidence_level"])
    primary = {int(h): int(L) for h, L in it["block_length_days"]["primary"].items()}
    lengths = [int(L) for L in it["block_length_days"]["sensitivity"]]
    assert all(primary[h] in lengths for h in primary)

    tests, intervals = [], []
    idx_cache: dict[tuple[int, int], np.ndarray] = {}
    for (target, h, family, model, fs), g in pairs.groupby(["target", "h", "family", "model", "feature_set"],
                                                            sort=False):
        g = g.sort_values("date")
        n = len(g)
        y, scale = g["y"].to_numpy(float), g["scale"].to_numpy(float)
        for variant in SPEC["evaluation_variants"]:
            f_a, f_s = g["yhat_A"].to_numpy(float), g["yhat_set"].to_numpy(float)
            if variant == "closed_day_rule":
                f_a, f_s = apply_closed_day_rule(g["date"], f_a), apply_closed_day_rule(g["date"], f_s)
            e_a, e_s = y - f_a, y - f_s
            base = {"variant": variant, "target": target, "h": int(h), "family": family, "model": model,
                    "feature_set": fs}
            for loss in ["se", "ae"]:
                la = float(np.mean(e_a ** 2 if loss == "se" else np.abs(e_a)))
                ls = float(np.mean(e_s ** 2 if loss == "se" else np.abs(e_s)))
                r = dm_hln(e_s, e_a, int(h), loss, kernel="rectangular")  # negative: the set is more accurate
                row = {**base, "loss": loss, "n": n, "mean_loss_A": la, "mean_loss_set": ls,
                       "mean_loss_diff": r["mean_loss_diff"], "loss_change_pct": 100 * (ls / la - 1),
                       "dm_hln": r["dm_hln"], "p_value": r["p_value"], "variance_status": r["variance_status"]}
                if loss == "se" and family in NESTED:
                    cw = clark_west(y, f_a, f_s, int(h))
                    row.update({k: v for k, v in cw.items() if k.startswith("cw_")})
                tests.append(row)
            for L in lengths:
                if (int(h), L) not in idx_cache:
                    idx_cache[(int(h), L)] = circular_block_indices(n, L, n_res,
                                                                    np.random.default_rng([seed, int(h), L]))
                for s in interval_rows(e_a, e_s, scale, idx_cache[(int(h), L)], level):
                    intervals.append({**base, **s, "block_length_days": L,
                                      "block_role": "primary" if primary[int(h)] == L else "sensitivity",
                                      "n_days": n, "n_resamples": n_res})

    tests = pd.DataFrame(tests)
    fam = ["variant", "target", "h", "family", "loss"]
    tests["p_holm"] = tests.groupby(fam)["p_value"].transform(holm)
    tests["holm_family_size"] = tests.groupby(fam)["p_value"].transform("size")
    has_cw = tests["cw_p_value"].notna()
    tests.loc[has_cw, "cw_p_holm"] = tests[has_cw].groupby(fam)["cw_p_value"].transform(holm)
    front = [*KEYS, "loss", "n", "mean_loss_A", "mean_loss_set", "mean_loss_diff", "loss_change_pct", "dm_hln",
             "p_value", "p_holm", "holm_family_size", "variance_status"]
    tests = tests[front + [c for c in tests.columns if c not in front]]
    intervals = pd.DataFrame(intervals)
    intervals["includes_zero"] = (intervals["ci_lo"] < 0) & (intervals["ci_hi"] > 0)

    # ---- consistency with the existing result files (which are not rewritten)
    def max_diff(a: pd.DataFrame, b: pd.DataFrame, on: list[str], cols: list[str]) -> float:
        m = a.merge(b, on=on, suffixes=("", "_ref"), validate="one_to_one")
        assert len(m) == len(a) > 0
        return float(max((m[c] - m[c + "_ref"]).abs().max() for c in cols))

    pub = tests[tests["variant"] == "published"]
    ref = pd.read_csv(RES / "dm_tests.csv")
    ref = ref[ref["family"] == "B_vs_A"].assign(model=lambda d: d["model_1"].str.replace("[B]", "", regex=False))
    d1 = max_diff(pub[pub["family"] == "B_vs_A"], ref, ["target", "h", "model", "loss"], ["dm_hln", "p_value", "p_holm"])
    ref = pd.read_csv(RES / "ablation_dm_tests.csv")
    ref = ref[ref["kernel"] == "rectangular"]
    d2 = max_diff(pub[pub["family"] == "ablation_vs_A"], ref, ["h", "model", "feature_set", "loss"],
                  ["dm_hln", "p_value", "p_holm"])
    ref = pd.read_csv(RES / "dm_tests_closed_days_rule.csv")
    ref = ref[ref["family"] == "B_vs_A"].assign(model=lambda d: d["model_1"].str.replace("[B]", "", regex=False))
    rule = tests[(tests["variant"] == "closed_day_rule") & (tests["family"] == "B_vs_A") & (tests["target"] == "revenue")]
    d3 = max_diff(rule, ref, ["h", "model", "loss"], ["dm_hln", "p_value", "p_holm"])
    ref = pd.read_csv(RES / "ci_b_minus_a.csv")
    ref = ref[(ref["metric"] == "mase") & (ref["block_role"] == "primary")].rename(
        columns={"change_pct": "estimate", "ci_lo_pct": "ci_lo", "ci_hi_pct": "ci_hi"})
    ref["variant"] = ref["variant"].map({"a_published": "published", "b_closed_day_rule": "closed_day_rule"})
    mine = intervals[(intervals["family"] == "B_vs_A") & (intervals["target"] == "revenue")
                     & (intervals["statistic"] == "mase_change_pct") & (intervals["block_role"] == "primary")]
    d4 = max_diff(mine, ref, ["variant", "h", "model", "block_length_days"], ["estimate", "ci_lo", "ci_hi"])
    for name, d in [("dm_tests.csv (B vs A)", d1), ("ablation_dm_tests.csv", d2),
                    ("dm_tests_closed_days_rule.csv (B vs A)", d3), ("ci_b_minus_a.csv (MASE, primary blocks)", d4)]:
        print(f"consistency with {name}: max |diff| = {d:.2e}")
        assert d < 2e-6, f"effect sizes do not reproduce {name}"

    tests.round(6).to_csv(RES / "effect_sizes_tests.csv", index=False)
    intervals.round(6).to_csv(RES / "effect_sizes_intervals.csv", index=False)

    pd.set_option("display.width", 250, "display.max_rows", 400)
    show = pub[pub["family"].isin(["B_vs_A", "B+_vs_A", "D_vs_A", "D+_vs_A"])]
    print(show[["target", "h", "family", "model", "loss", "loss_change_pct", "dm_hln", "p_value", "p_holm",
                "cw_stat", "cw_p_value", "cw_p_holm"]].round(3).to_string(index=False))
    iv = intervals[(intervals["variant"] == "published") & (intervals["statistic"] == "mase_change_pct")]
    print(iv.pivot_table(index=["target", "family", "feature_set", "model", "h"], columns="block_length_days",
                         values=["ci_lo", "ci_hi"], sort=False).round(1).to_string())
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
