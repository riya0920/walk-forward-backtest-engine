"""The skill-or-luck check, on made-up returns where the answer is known."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.reality_check import stationary_bootstrap_indices
from run_crsp_checks import luck, resampled_sums

FLAT = pd.Series(np.zeros(1000))


def noise(seed, edge=0.0):
    x = np.random.default_rng(seed).normal(0, 0.01, 1000)
    return pd.Series(np.expm1(x - x.mean() + edge))


def test_a_result_with_no_lead_looks_like_luck():
    k = luck(noise(0), FLAT)
    assert k["lead"] == pytest.approx(0, abs=1e-9)
    assert 0.45 < k["luck"] < 0.55
    assert k["low"] < 0 < k["high"]


def test_a_big_steady_lead_does_not_look_like_luck():
    k = luck(noise(0, edge=0.002), FLAT)
    assert k["luck"] < 0.001 and k["low"] > 0 and k["lead"] > k["needed"]


def test_a_steady_loss_is_not_called_skill():
    assert luck(noise(0, edge=-0.002), FLAT)["luck"] > 0.999


def test_pure_luck_is_called_skill_about_one_time_in_twenty():
    x = np.random.default_rng(3).normal(0, 0.01, (300, 500))
    hits = [luck(pd.Series(np.expm1(r)), pd.Series(np.zeros(500)), draws=500)["luck"] < 0.05 for r in x]
    assert 0.02 < np.mean(hits) < 0.09


def test_the_fast_replay_spreads_like_the_one_already_in_the_engine():
    rng = np.random.default_rng(5)
    x = np.convolve(rng.normal(0, 0.01, 619), np.ones(20) / 20, "valid")      # moves in runs
    x -= x.mean()
    old = [x[stationary_bootstrap_indices(600, 20, rng)].sum() for _ in range(2000)]
    assert resampled_sums(x).std() == pytest.approx(np.std(old), rel=0.08)
