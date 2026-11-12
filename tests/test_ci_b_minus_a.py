"""Tests for the block-bootstrap intervals of Model B vs Model A (src/ci_b_minus_a.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ci_b_minus_a as CI  # noqa: E402


def test_block_indices_are_circular_blocks_and_deterministic():
    n, L = 30, 7
    idx = CI.circular_block_indices(n, L, 200, np.random.default_rng([42, 1, L]))
    assert idx.shape == (200, n) and idx.min() >= 0 and idx.max() < n
    blocks = idx[:, :28].reshape(200, 4, L)
    assert np.all((blocks[:, :, 1:] - blocks[:, :, :-1]) % n == 1)  # consecutive days inside each block
    again = CI.circular_block_indices(n, L, 200, np.random.default_rng([42, 1, L]))
    assert np.array_equal(idx, again)


def test_identical_models_give_zero_change_and_zero_width():
    rng = np.random.default_rng(0)
    e, scale = rng.normal(0, 10, 120), np.full(120, 5.0)
    idx = CI.circular_block_indices(120, 7, 500, rng)
    s = CI.bootstrap_summary(e, e.copy(), scale, idx)
    for m in CI.METRICS:
        assert s[m]["change_pct"] == 0 and s[m]["ci_lo_pct"] == 0 and s[m]["ci_hi_pct"] == 0


def test_clear_improvement_is_detected_with_the_right_sign():
    rng = np.random.default_rng(1)
    e_a, scale = rng.normal(0, 10, 300), np.full(300, 5.0)
    e_b = 0.5 * e_a + rng.normal(0, 0.5, 300)  # Model B: about half the error of Model A
    idx = CI.circular_block_indices(300, 7, 2000, rng)
    s = CI.bootstrap_summary(e_a, e_b, scale, idx)
    for m in CI.METRICS:
        assert s[m]["ci_lo_pct"] < s[m]["change_pct"] < s[m]["ci_hi_pct"] < 0
        assert -60 < s[m]["change_pct"] < -40
        assert 0 < s[m]["mde80_pct"] < s[m]["mde80_family3_pct"]


def test_point_estimates_match_direct_computation():
    rng = np.random.default_rng(2)
    e_a, e_b, scale = rng.normal(0, 3, 50), rng.normal(0, 4, 50), rng.uniform(1, 2, 50)
    r = CI.relative_changes(e_a, e_b, scale)
    assert r["mae"] == pytest.approx(100 * (np.abs(e_b).mean() / np.abs(e_a).mean() - 1))
    assert r["mase"] == pytest.approx(100 * ((np.abs(e_b) / scale).mean() / (np.abs(e_a) / scale).mean() - 1))
    assert r["rmse"] == pytest.approx(100 * (np.sqrt((e_b ** 2).mean()) / np.sqrt((e_a ** 2).mean()) - 1))
