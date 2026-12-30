"""Loss estimates, their checks and the replays, on small hand-made tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine import tail_risk as tr
from engine import walkforward as wf
from engine.cross_section import Momentum, Past, Reversal
from tests.test_walkforward import make


def table(rows, names="AB"):
    return pd.DataFrame(rows, index=pd.bdate_range("2020-01-01", periods=len(rows)), columns=list(names))


def test_tail_is_the_kth_worst_day_and_the_average_of_the_k_worst():
    days = np.random.default_rng(0).permutation(np.r_[-0.10, -0.08, -0.06, -0.04, -0.02, np.zeros(95)])
    assert tr.tail(days, 0.95) == pytest.approx((0.02, 0.06))
    assert tr.tail(days, 0.99) == pytest.approx((0.10, 0.10))
    with pytest.raises(ValueError):
        tr.tail(np.zeros(20), 0.99)


def test_estimate_uses_the_holdings_of_today_and_a_short_gains_when_it_falls():
    moves = table([[-0.10, -0.10], [0.02, 0.00], [0.00, 0.04], [0.01, 0.01]])
    market = pd.Series(0.0, index=moves.index)
    got = lambda w: tr.estimate(moves, market, w, moves.index[-1], 4, [0.75])
    assert got({"A": 1.0})["var_75%"] == pytest.approx(0.10)
    assert got({"A": 0.5, "B": -0.5})["var_75%"] == pytest.approx(0.02)     # the day B rose 4%
    assert got({"A": 0.5})["es_75%"] == pytest.approx(0.05)                 # half is in cash


def test_estimate_never_sees_a_later_day():
    moves = table(np.random.default_rng(1).normal(0, 0.01, (30, 2)))
    market = moves["A"] * 0.5
    today = moves.index[19]
    before = tr.estimate(moves, market, {"A": 0.6, "B": 0.4}, today, 20, [0.95])
    moves.iloc[20:], market.iloc[20:] = -0.9, -0.9
    assert tr.estimate(moves, market, {"A": 0.6, "B": 0.4}, today, 20, [0.95]) == before


def test_a_day_with_no_price_gets_the_markets_move_and_is_counted():
    moves = table([[np.nan, 0.01], [np.nan, 0.01], [0.02, 0.01], [0.02, 0.01]])
    market = pd.Series([-0.07, 0.0, 0.0, 0.0], index=moves.index)
    got = tr.estimate(moves, market, {"A": 1.0}, moves.index[-1], 4, [0.75])
    assert got["var_75%"] == pytest.approx(0.07) and got["filled"] == pytest.approx(0.5)
    assert moves["A"].isna().sum() == 2                                      # original unchanged


def check(past, level=0.95):
    past = np.asarray(past, bool)
    result = pd.Series(np.where(past, -0.03, 0.01))
    flat = pd.Series(0.02, index=result.index)
    return tr.held_up(result, flat, flat, level)


def test_the_right_number_of_spread_out_days_passes_both():
    got = check(np.arange(1000) % 20 == 7)
    assert got["past"] == 50 and got["count_p"] == pytest.approx(1.0)
    assert got["average_loss_past"] == pytest.approx(0.03) and got["es_those_days"] == pytest.approx(0.02)


def test_too_many_days_fails_the_count_and_a_block_fails_the_clusters():
    many = check(np.arange(1000) % 10 == 7)
    # 100 days instead of 50, worked out by hand
    lr = 2 * (100 * np.log(0.10 / 0.05) + 900 * np.log(0.90 / 0.95))
    assert many["count_p"] == pytest.approx(float(tr.chi2.sf(lr, 1))) and many["count_p"] < 0.001
    block = check(np.arange(1000) < 50)
    assert block["count_p"] == pytest.approx(1.0) and block["cluster_p"] < 0.001


def test_no_day_past_the_line_does_not_break_the_tests():
    got = check(np.zeros(500, bool), 0.99)
    assert got["past"] == 0 and got["count_p"] < 0.05 and got["cluster_p"] == pytest.approx(1.0)


def test_replay_buys_once_and_keeps():
    moves = table([[0.5, 0.0], [-0.5, 0.0], [np.nan, 0.10]])
    market = pd.Series([0.0, 0.0, -0.2], index=moves.index)
    got = tr.replay(moves, market, {"A": 0.5, "B": -0.5}, moves.index[0], moves.index[-1])
    # A: 0.5 -> 0.75 -> 0.375 -> 0.30. The short in B loses 0.05 on the last day.
    assert got["total"] == pytest.approx(0.30 - 0.5 - 0.05)
    assert got["worst_fall"] == pytest.approx(0.75 / 1.25 - 1) and got["never_traded"] == 0


def test_the_account_tells_what_it_holds_and_watching_changes_nothing(monkeypatch):
    from engine.crsp import settings
    monkeypatch.setattr(settings, "FIRST_TRADE_MONTH", "2002-01")
    m = make(end="2002-06-28", dead={3: (pd.Timestamp("2002-03-13"), -1.0)})
    past, seen = Past(m), {}
    run = lambda **kw: wf.trade(m, past, lambda month: Momentum(3, names=5), "2002-01", **kw)
    watched = run(on_close=lambda date, w: seen.__setitem__(date, w))
    pd.testing.assert_series_equal(watched.returns, run().returns)
    decided = seen[pd.Timestamp("2002-01-31")]              # trades at the next open
    assert decided == pytest.approx(Momentum(3, names=5).target(past, m.calendar.get_loc("2002-01-31"), ()))
    # on a day with no trade, the holdings and the day's moves give the account's return
    a, b = pd.Timestamp("2002-02-12"), pd.Timestamp("2002-02-13")
    assert sum(w * m.ret.loc[b, t] for t, w in seen[a].items()) == pytest.approx(watched.returns[b])
    assert all(3 not in w for d, w in seen.items() if d >= pd.Timestamp("2002-03-13"))


def test_the_whole_report_runs_on_a_made_up_market(tmp_path, monkeypatch):
    import run_crsp_risk as rr
    from engine.crsp import settings
    for k, v in dict(TRAIN_MONTHS=12, VALIDATE_MONTHS=6, SKIP_MONTHS=1, TEST_MONTHS=2, FIRST_TRADE_MONTH="2002-01",
                     VAR_WINDOW_DAYS=100, REPLAYS={"a bad month": ("2004-03-01", "2004-03-31")}).items():
        monkeypatch.setattr(settings, k, v)
    monkeypatch.setattr(rr, "PERIODS", {"2005 to 2017": (None, "2004-06"), "2018 to 2025": ("2004-08", None)})
    monkeypatch.setattr(rr, "momentum_versions", lambda: [Momentum(m, names=5) for m in (3, 6)])
    monkeypatch.setattr(rr, "reversal_versions", lambda: [Reversal(d, names=5) for d in (5, 10)])
    rr.work(make(), lambda _: None, tmp_path)
    text = rr.report(tmp_path, tmp_path / "r.md")
    days = pd.read_parquet(tmp_path / "days.parquet")
    assert "nan" not in text and days.notna().all().all() and (days["es_99%"] >= days["var_99%"]).all()
    # made-up moves have no crashes or clusters, so the 95% line should hold up
    assert 0.02 < (-days["result"] > days["var_95%"]).mean() < 0.09


# ---- the second version: adjusted for recent weeks ----------------------------------

def adjusted(moves, today, for_day, weight=0.94, days=100):
    return tr.adjusted(moves, moves["A"] * 0, {"A": 1.0}, today, for_day, days, [0.95], weight, "2026-01-01")


def calm_then(size, last=30, days=100):
    """Days of 1% up and down, then `last` days of `size`, ending on 2026-01-30."""
    move = np.where(np.arange(days) < days - last, 0.01, size) * np.where(np.arange(days) % 2, 1, -1)
    return pd.DataFrame({"A": move}, index=pd.bdate_range(end="2026-01-30", periods=days))


def test_roughness_by_hand():
    assert tr.roughness(np.array([0.01, -0.01, 0.01]), 0.94) == pytest.approx(1.0)
    # weights 0.25, 0.5, 1: (0.25 + 0.5 + 4) / 1.75 against (1 + 1 + 4) / 3
    assert tr.roughness(np.array([1.0, 1.0, 2.0]), 0.5) == pytest.approx(np.sqrt((4.75 / 1.75) / 2))
    assert tr.roughness(np.zeros(5), 0.94) == 1.0


def test_the_number_goes_up_after_rough_days_and_down_after_calm_ones():
    today, tomorrow = pd.Timestamp("2026-01-30"), pd.Timestamp("2026-02-02")
    for size, higher in ((0.03, True), (0.002, False)):
        moves = calm_then(size)
        plain = tr.estimate(moves, moves["A"] * 0, {"A": 1.0}, today, 100, [0.95])
        new = adjusted(moves, today, tomorrow)
        assert (new["var_95%"] > plain["var_95%"]) == higher
        assert new["var_95%"] == pytest.approx(plain["var_95%"] * new["roughness"])
        assert new["es_95%"] == pytest.approx(plain["es_95%"] * new["roughness"])


def test_it_refuses_a_day_before_2026_and_never_sees_a_later_day():
    moves = calm_then(0.03, days=140)
    with pytest.raises(ValueError, match="only be used from"):
        adjusted(moves, moves.index[110], pd.Timestamp("2025-12-31"))
    today, tomorrow = moves.index[-10], moves.index[-9]
    before = adjusted(moves, today, tomorrow)
    moves.iloc[-9:] = -0.9
    assert adjusted(moves, today, tomorrow) == before
    with pytest.raises(ValueError, match="later day"):
        adjusted(moves, today, today)


def test_costs_added_back_give_the_same_days_as_an_account_that_pays_none(monkeypatch):
    from engine.crsp import settings
    from engine.portfolio import ParticipationCost
    monkeypatch.setattr(settings, "FIRST_TRADE_MONTH", "2002-01")
    m = make(end="2002-06-28")
    run = lambda: wf.trade(m, Past(m), lambda month: Momentum(3, names=5), "2002-01")
    paid = run()
    monkeypatch.setattr(ParticipationCost, "cost_bps", lambda *a, **k: 0.0)
    free = run()
    assert paid.daily_costs.sum() == pytest.approx(paid.costs_paid) and paid.costs_paid > 0
    assert (paid.daily_costs > 0).sum() == paid.n_rebalances
    pd.testing.assert_series_equal(tr.before_costs(paid.returns, paid.daily_costs), free.returns, atol=1e-12)
