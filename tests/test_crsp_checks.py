"""The skill-or-luck check, on made-up returns where the answer is known."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.reality_check import stationary_bootstrap_indices
from run_crsp_checks import deflated, explain, luck, reality_check, resampled_sums, t_stat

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


def test_t_stat_by_hand():
    # average 2, spread 1, 4 days: 2 / (1 / 2) = 4, with the spread worked out as 1.1547
    assert t_stat(pd.Series([1.0, 3.0, 1.0, 3.0])) == pytest.approx(2 / (2 / 3 ** 0.5 / 2))


def test_trying_more_versions_makes_the_same_best_less_convincing(monkeypatch):
    monkeypatch.setattr("run_crsp_checks.DRAWS", 300)
    x = np.random.default_rng(0).normal(0, 0.01, (600, 20))
    x -= x.mean(axis=0)
    x[:, 0] += 0.0008                                   # one version is a little ahead
    many, zero = pd.DataFrame(x).rename(columns=str), pd.Series(np.zeros(600))
    one, all_ = reality_check(many[["0"]], zero), reality_check(many, zero)
    assert one["best"] == all_["best"] == "0"
    assert one["luck"] < 0.1 < all_["luck"]
    assert deflated(many[["0"]], zero)["score"] > deflated(many, zero)["score"]


def test_reality_check_on_one_version_agrees_with_the_simple_check(monkeypatch):
    monkeypatch.setattr("run_crsp_checks.DRAWS", 2000)
    x = pd.Series(np.random.default_rng(1).normal(0.0003, 0.01, 600))
    zero = pd.Series(np.zeros(600))
    simple = (resampled_sums((x - x.mean()).to_numpy(), draws=2000) >= x.sum()).mean()
    assert reality_check(x.to_frame("only"), zero)["luck"] == pytest.approx(simple, abs=0.04)


def patterns(n=2000):
    x = np.random.default_rng(2).normal(0, 0.01, (n, 4))
    return pd.DataFrame(x, columns=["market", "small", "cheap", "momentum"])


def test_a_strategy_made_of_known_patterns_has_nothing_left_over():
    p = patterns()
    k = explain(1.2 * p["market"] + 0.5 * p["momentum"], p)
    assert k["amounts"] == pytest.approx({"market": 1.2, "small": 0, "cheap": 0, "momentum": 0.5}, abs=1e-9)
    assert k["left"] == pytest.approx(0, abs=1e-9) and k["share"] == pytest.approx(1)


def test_something_new_is_left_over():
    p = patterns()
    own = np.random.default_rng(9).normal(0, 0.005, len(p))
    k = explain(p["market"] + own - own.mean() + 0.001, p)
    assert k["left"] == pytest.approx(0.252, abs=0.01)
    assert k["t"] > 5 and k["careful_t"] > 5


def test_the_careful_t_stat_is_smaller_when_days_depend_on_each_other():
    p = patterns()
    runs = np.convolve(np.random.default_rng(4).normal(0, 0.01, len(p) + 9), np.ones(10) / 10, "valid")
    k = explain(pd.Series(runs - runs.mean() + 0.001), p)
    assert 0 < k["careful_t"] < 0.6 * k["t"]
