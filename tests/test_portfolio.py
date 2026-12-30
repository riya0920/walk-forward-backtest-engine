"""The portfolio's daily accounting, on small tables worked out by hand."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.backtest import buy_and_hold
from engine.portfolio import ParticipationCost, momentum_rank, run_portfolio, simulate
from engine.strategies import make_synthetic_prices
from engine.universe import Listing, Universe

FREE = ParticipationCost(fixed_bps=0.0, impact_bps_at_full_participation=0.0)
FLAT = ParticipationCost(fixed_bps=100.0, impact_bps_at_full_participation=0.0)     # 1%


def universe(opens, closes, dead=None, **more):
    """`dead`: {name: (day number, return)}."""
    n = len(next(iter(closes.values())))
    idx = pd.bdate_range("2025-01-01", periods=n)
    parts = {"open": opens, "close": closes, **more}
    prices = pd.concat({k: pd.DataFrame(v, index=idx, dtype=float) for k, v in parts.items()}, axis=1)
    dead = dead or {}
    return Universe(prices, [
        Listing(t, idx[0], idx[dead[t][0]], "dropped", dead[t][1]) if t in dead
        else Listing(t, idx[0], None, None, 0.0) for t in closes])


def fixed(*order):
    """Ranks names in this order, whatever the prices say."""
    return lambda hist: pd.Series({t: -order.index(t) for t in hist.columns if t in order},
                                  dtype=float)


def run(uni, rank, top_n=1, every=100, lookback=1, costs=FREE):
    return run_portfolio(uni, rank, top_n=top_n, rebalance_every=every,
                         lookback=lookback, costs=costs)


def test_the_overnight_move_is_earned():
    # every gain happens overnight: nothing between open and close
    p = [100, 100, 110, 121, 133.1]
    flat = [10.0] * 5
    res = run(universe({"A": p, "B": flat}, {"A": p, "B": flat}), fixed("A", "B"))
    # decided on day 1, bought at day 2's open (110), so nights 3 and 4 count
    assert res.equity.tolist() == pytest.approx([1, 1, 1, 1.1, 1.21])


def test_each_result_is_dated_the_day_it_was_earned():
    o = [100, 100, 100, 100, 100]
    c = [100, 100, 105, 100, 100]
    res = run(universe({"A": o, "B": o}, {"A": c, "B": o}), fixed("A", "B"))
    assert res.returns.tolist() == pytest.approx([0, 0, 0.05, 100 / 105 - 1, 0])


def test_on_a_trade_day_old_names_carry_the_night_and_new_names_the_day():
    # day 3: A gaps up 10% then gives nothing more; B gaps up 50%, then gains 20%
    a_o, a_c = [100, 100, 100, 110, 110], [100, 100, 100, 121, 110]
    b_o, b_c = [100, 100, 100, 150, 180], [100, 100, 100, 180, 180]
    uni = universe({"A": a_o, "B": b_o}, {"A": a_c, "B": b_c})
    order = iter([fixed("A", "B"), fixed("B", "A"), fixed("B", "A")])
    res = run(uni, lambda h: next(order)(h), every=1)
    assert res.returns.iloc[3] == pytest.approx(1.10 * 1.20 - 1)     # not B's 50% gap


def test_holdings_drift_until_the_next_rebalance():
    a, b = [100, 100, 100, 200, 400], [100, 100, 100, 100, 100]
    res = run(universe({"A": a, "B": b}, {"A": a, "B": b}), fixed("A", "B"), top_n=2)
    # half in each, never touched again: (4 + 1) / 2, not 1.5 x 1.5
    assert res.equity.iloc[-1] == pytest.approx(2.5)
    assert res.turnover == pytest.approx(1.0) and res.n_rebalances == 1


def test_rebalancing_after_drift_is_counted_as_trading():
    a, b = [100, 100, 100, 200, 200, 200], [100] * 6
    res = run(universe({"A": a, "B": b}, {"A": a, "B": b}), fixed("A", "B"), top_n=2, every=2)
    # bought 1.0; then 2/3 and 1/3 go back to a half each: 1/6 + 1/6
    assert res.turnover == pytest.approx(1.0 + 1 / 3)


def test_costs_are_taken_from_the_account():
    p = [100.0] * 5
    res = run(universe({"A": p, "B": p}, {"A": p, "B": p}), fixed("A", "B"), costs=FLAT)
    assert res.equity.iloc[-1] == pytest.approx(0.99) and res.costs_paid == pytest.approx(0.01)


def test_the_cost_of_leaving_a_dead_name_is_taken_from_the_account():
    p = [100.0] * 6
    res = run(universe({"A": p, "B": p}, {"A": p, "B": p}, dead={"A": (3, 0.0)}),
              fixed("A", "B"), costs=FLAT)
    assert res.costs_paid == pytest.approx(0.02)
    assert res.equity.iloc[-1] == pytest.approx(0.99 * 0.99)


def test_each_name_pays_for_its_own_past_volume():
    p = [100.0] * 5
    uni = universe({"A": p, "B": p}, {"A": p, "B": p},
                   volume_usd={"A": [1, 100.0, 1, 1, 1], "B": [1, 400.0, 1, 1, 1]})
    cost = ParticipationCost(fixed_bps=0, impact_bps_at_full_participation=100, portfolio_usd=200)
    res = run(uni, fixed("A", "B"), top_n=2, costs=cost)
    # $100 of each. A: 100% of its volume, 100bps. B: 25%, so 50bps. Decision day's volume.
    assert res.costs_paid == pytest.approx(0.5 * 0.01 + 0.5 * 0.005)


def test_unknown_volume_stops_the_run():
    p = [100.0] * 5
    uni = universe({"A": p, "B": p}, {"A": p, "B": p},
                   volume_usd={"A": [np.nan] * 5, "B": [1.0] * 5})
    with pytest.raises(ValueError, match="no past volume"):
        run(uni, fixed("A", "B"))


def test_a_split_is_neither_a_loss_nor_a_bad_rank():
    # A splits 2:1 on day 3 and is really up 10%; B is up 1%
    a, b = [100, 100, 100, 55, 55, 55, 55], [100, 100, 100, 101, 101, 101, 101]
    ret = {"A": [np.nan, 0, 0, 0.10, 0, 0, 0], "B": [np.nan, 0, 0, 0.01, 0, 0, 0]}
    uni = universe({"A": a, "B": b}, {"A": a, "B": b}, ret=ret)
    held = run(uni, fixed("A", "B"))
    assert held.equity.iloc[-1] == pytest.approx(1.10)
    seen = []
    run(uni, lambda h: (seen.append(momentum_rank(h)), momentum_rank(h))[1], lookback=4)
    assert seen[0]["A"] == pytest.approx(0.10) and seen[0]["B"] == pytest.approx(0.01)


def test_a_day_with_no_price_keeps_the_last_value_and_loses_no_move():
    a = [100, 100, 100, np.nan, 120, 120]
    b = [100.0] * 6
    res = run(universe({"A": a, "B": b}, {"A": a, "B": b}), fixed("A", "B"))
    assert res.equity.tolist() == pytest.approx([1, 1, 1, 1, 1.2, 1.2])


def test_trading_a_name_with_no_open_stops_the_run():
    a_o = [100, 100, np.nan, 100, 100]
    p = [100.0] * 5
    with pytest.raises(ValueError, match="no rule has been agreed"):
        run(universe({"A": a_o, "B": p}, {"A": p, "B": p}), fixed("A", "B"))


def test_a_name_with_no_price_on_its_delisting_day_is_settled_once():
    # as in CRSP: the delisting day has a return but no price
    a = [100, 100, 100, 100, np.nan, np.nan]
    p = [100.0] * 6
    uni = universe({"A": a, "B": p}, {"A": a, "B": p}, dead={"A": (4, -0.4)})
    assert run(uni, fixed("A", "B")).equity.iloc[-1] == pytest.approx(0.6)
    # picked again the evening before: the loss is taken, and A is not bought back
    again = run(uni, fixed("A", "B"), every=2)
    assert again.delist_hits == 1 and again.equity.iloc[4] == pytest.approx(0.6)


def test_matches_the_single_stock_engine():
    f = make_synthetic_prices(n=400)
    two = pd.concat({k: pd.DataFrame({"A": f[k], "B": f[k]}) for k in ("open", "close")}, axis=1)
    uni = Universe(two, [Listing(t, f.index[0], None, None, 0.0) for t in "AB"])
    res = run_portfolio(uni, momentum_rank, top_n=2, rebalance_every=10_000, costs=FREE)
    one = buy_and_hold(f)
    # both buy at the open after bar 60 and hold to the end
    assert res.equity.iloc[-1] == pytest.approx(one.equity.iloc[-1])


def test_returns_and_equity_agree():
    rng = np.random.default_rng(0)
    c = {t: 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 200))) for t in "ABCDE"}
    o = {t: v * np.exp(rng.normal(0, 0.005, 200)) for t, v in c.items()}
    res = run(universe(o, c, dead={"C": (90, -1.0)}), momentum_rank, top_n=2, every=5,
              lookback=20, costs=ParticipationCost())
    assert (1 + res.returns).cumprod().tolist() == pytest.approx(res.equity.tolist())


# ---- shorts, fees, interest, postponed trades --------------------------------------

def sim(closes, plan, opens=None, **kw):
    """`plan`: {day number: weights decided at that close}."""
    idx = pd.bdate_range("2025-01-01", periods=len(next(iter(closes.values()))))
    c = pd.DataFrame(closes, index=idx, dtype=float)
    o = c if opens is None else pd.DataFrame(opens, index=idx, dtype=float)
    r = c / c.ffill().shift(1) - 1
    for k in ("cash_rate", "ignore_moves"):
        if k in kw:
            kw[k] = (pd.Series if k == "cash_rate" else pd.DataFrame)(kw[k], index=idx)
    return simulate(c, o, r, lambda i, held: plan.get(i), **{"costs": FREE, **kw})


def test_a_short_gains_when_the_price_falls():
    # long A +10%, short B -20%, half the account each: 0.5 x 0.1 + 0.5 x 0.2
    res = sim({"A": [10, 10, 11], "B": [10, 10, 8]}, {0: {"A": 0.5, "B": -0.5}})
    assert res.equity.iloc[-1] == pytest.approx(1.15)
    up = sim({"A": [10, 10, 10], "B": [10, 10, 12]}, {0: {"A": 0.5, "B": -0.5}})
    assert up.equity.iloc[-1] == pytest.approx(0.90)


def test_shorts_pay_the_borrowing_fee_each_night():
    res = sim({"A": [10] * 4, "B": [10] * 4}, {0: {"B": -0.5}}, borrow_annual=0.252)
    # bought at day 1's open, so two nights: 0.5 x 0.252 / 252 each
    assert res.equity.iloc[-1] == pytest.approx(1 - 2 * 0.0005)
    assert res.borrow_paid == pytest.approx(0.001, rel=1e-3)


def test_unused_cash_earns_interest_and_short_sale_money_counts():
    rate = [0.01] * 4
    assert sim({"A": [10] * 4}, {}, cash_rate=rate).equity.iloc[-1] == pytest.approx(1.01 ** 3)
    # long 0.5 and short 0.5 leaves a whole account of cash
    both = sim({"A": [10] * 4, "B": [10] * 4}, {0: {"A": 0.5, "B": -0.5}}, cash_rate=rate)
    assert both.equity.iloc[-1] == pytest.approx(1.01 ** 3)
    # fully invested: only the night before buying
    full = sim({"A": [10] * 4}, {0: {"A": 1.0}}, cash_rate=rate)
    assert full.equity.iloc[-1] == pytest.approx(1.01)


def test_a_trade_with_no_open_is_tried_again_the_next_day():
    # A has no open on day 1; it is bought on day 2 at 20, B on day 1 as planned
    res = sim({"A": [10, 20, 20, 30], "B": [10, 10, 10, 10]}, {0: {"A": 0.5, "B": 0.5}},
              opens={"A": [10, np.nan, 20, 30], "B": [10] * 4}, postpone_missing=True)
    assert res.equity.tolist() == pytest.approx([1, 1, 1, 1.25])
    assert res.postponed == 1 and res.n_rebalances == 1


def test_a_newer_decision_replaces_a_waiting_trade():
    res = sim({"A": [10, 10, 10, 20], "B": [10, 10, 10, 10]}, {0: {"A": 1.0}, 1: {"B": 1.0}},
              opens={"A": [10, np.nan, 10, 20], "B": [10] * 4}, postpone_missing=True)
    assert res.equity.iloc[-1] == pytest.approx(1.0) and res.n_rebalances == 2


def test_a_waiting_trade_in_a_stock_that_dies_is_dropped():
    c = {"A": [10, 10, np.nan, np.nan], "B": [10] * 4}
    day = pd.bdate_range("2025-01-01", periods=4)[2]
    res = sim(c, {0: {"A": 0.5, "B": 0.5}}, opens={"A": [10, np.nan, np.nan, np.nan], "B": [10] * 4},
              postpone_missing=True, deaths={"A": (day, -1.0)})
    assert res.equity.iloc[-1] == pytest.approx(1.0) and res.delist_hits == 0


def test_costs_can_grow_with_the_account():
    c = {"A": [10, 10, 40, 40, 40], "B": [10] * 5}
    plan = {0: {"A": 1.0}, 2: {"B": 1.0}}
    kw = dict(fixed_bps=0, impact_bps_at_full_participation=100, portfolio_usd=1, daily_volume_usd=100)
    fixed_size = sim(c, plan, costs=ParticipationCost(**kw)).costs_paid
    grown = sim(c, plan, costs=ParticipationCost(**kw, grows_with_account=True)).costs_paid
    # the account is 4x bigger by the second trade, so its square-root cost is 2x
    first, second = 0.001, 0.001 + 0.001
    assert fixed_size == pytest.approx(first + second, rel=1e-3)
    assert grown == pytest.approx(first + 2 * second, rel=2e-3)


def test_an_ignored_move_counts_as_a_flat_day():
    c = {"A": [10, 10, 15, 16.5]}
    flags = {"A": [False, False, True, False]}
    assert sim(c, {0: {"A": 1.0}}, ignore_moves=flags).equity.tolist() == pytest.approx([1, 1, 1, 1.1])


def test_a_holding_whose_price_stops_is_closed_after_the_agreed_days():
    # A's price stops after day 2; with a limit of 2, day 5 is its third day without one
    a = [10, 10, 12, np.nan, np.nan, np.nan, np.nan, 99]
    c = {"A": a, "B": [10] * 8}
    kept = sim(c, {0: {"A": 1.0}}, postpone_missing=True)
    shut = sim(c, {0: {"A": 1.0}}, postpone_missing=True, give_up_after=2, costs=FLAT)
    assert kept.given_up == 0 and kept.equity.iloc[-1] == pytest.approx(9.9)
    assert shut.given_up == 1
    # bought for 1%, up 20%, closed at 12 for 1%; the later 99 never counts
    assert shut.equity.iloc[4] == pytest.approx(0.99 * 1.2)
    assert shut.equity.iloc[5:].tolist() == pytest.approx([0.99 * 1.2 * 0.99] * 3)


def test_a_short_gap_does_not_close_a_holding():
    c = {"A": [10, 10, np.nan, np.nan, 11]}
    res = sim(c, {0: {"A": 1.0}}, postpone_missing=True, give_up_after=2)
    assert res.given_up == 0 and res.equity.iloc[-1] == pytest.approx(1.1)
