"""Task 8: dead companies, on hand-made tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.crsp import settings
from engine.crsp.checks import DuplicateKeyError
from engine.crsp.delisting import UnmappedDelistingError, fill_delisting_returns
from engine.portfolio import ParticipationCost, run_portfolio
from engine.universe import Listing, Universe

D = pd.bdate_range("2025-03-03", periods=8)


def life(permno, last_ret, n=3):
    """n ordinary days, then the CIZ delisting row with DlyRet = last_ret."""
    return pd.DataFrame({
        "permno": permno, "dlycaldt": D[:n + 1],
        "dlyprc": [10.0] * n + [0.0], "dlyret": [np.nan] + [0.0] * (n - 1) + [last_ret],
        "dlydelflg": ["N"] * n + ["Y"],
    })


def delist(*rows):
    return pd.DataFrame([{"permno": p, "deldlydt": D[3], "delactiontype": a}
                         for p, a in rows],
                        columns=["permno", "deldlydt", "delactiontype"])


def fill(daily, dl, **kw):
    return fill_delisting_returns(daily, dl, **kw)


def last_row(out, permno):
    return out[out.permno == permno].iloc[-1]


@pytest.mark.parametrize("action,expected", [
    ("GDR", settings.MISSING_DELIST_RETURN_DROPPED),
    ("GLI", settings.MISSING_DELIST_RETURN_DROPPED),
    ("MER", settings.MISSING_DELIST_RETURN_MERGED),
    ("GEX", settings.MISSING_DELIST_RETURN_MERGED),
])
def test_missing_return_gets_the_default_for_its_kind(action, expected):
    row = last_row(fill(life(1, np.nan), delist((1, action))), 1)
    assert row.delisted and row.delist_ret_missing
    assert row.delist_return_used == expected
    assert pd.isna(row.dlyret)                       # original untouched


def test_crsp_return_is_used_as_is_and_not_applied_twice():
    out = fill(life(1, -0.42), delist((1, "GDR")))
    row = last_row(out, 1)
    assert not row.delist_ret_missing
    assert row.delist_return_used == pytest.approx(-0.42)
    assert row.dlyret == pytest.approx(-0.42)


def test_rerun_at_minus_thirty_percent():
    row = last_row(fill(life(1, np.nan), delist((1, "GDR")), dropped_default=-0.30), 1)
    assert row.delist_return_used == pytest.approx(-0.30)


def test_unmapped_kind_with_no_return_stops():
    with pytest.raises(UnmappedDelistingError):
        fill(life(1, np.nan), delist((1, "LOS")))
    with pytest.raises(UnmappedDelistingError):
        fill(life(1, np.nan), delist())                 # no StkDelists record


def test_unmapped_kind_with_a_return_passes():
    row = last_row(fill(life(1, 0.03), delist((1, "LOS"))), 1)
    assert row.delist_type == "unmapped" and row.delist_return_used == pytest.approx(0.03)


def test_ordinary_rows_are_not_delistings():
    out = fill(life(1, np.nan), delist((1, "GDR")))
    first = out.iloc[:3]
    assert not first.delisted.any() and not first.delist_ret_missing.any()
    assert first.delist_return_used.isna().all() and first.delist_type.isna().all()


def test_originals_unchanged():
    d = life(1, np.nan)
    out = fill(d, delist((1, "GDR")))
    pd.testing.assert_frame_equal(out[d.columns], d)


def test_join_check_fails_on_two_records_for_one_delisting():
    with pytest.raises(DuplicateKeyError):
        fill(life(1, np.nan), delist((1, "GDR"), (1, "MER")))


# ---- the portfolio books it and the position becomes cash ------------------------

FREE = ParticipationCost(fixed_bps=0.0, impact_bps_at_full_participation=0.0)


def universe_with_crsp_death(delist_ret: float):
    """A, B, C flat at 10. A dies on D[4] at delist_ret; afterwards A's price
    (which no one should be able to trade) doubles every day."""
    flat = pd.Series(10.0, index=D)
    a_close = pd.Series([10.0] * 5 + [20.0, 40.0, 80.0], index=D)
    a_open = pd.Series([10.0] * 6 + [20.0, 40.0], index=D)
    prices = pd.concat({"close": pd.DataFrame({"A": a_close, "B": flat, "C": flat}),
                        "open": pd.DataFrame({"A": a_open, "B": flat, "C": flat})}, axis=1)
    return Universe(prices, [
        Listing("A", D[0], D[4], "dropped", delist_ret),
        Listing("B", D[0], None, None, 0.0),
        Listing("C", D[0], None, None, 0.0),
    ])


def prefer_a(hist):
    return pd.Series({t: {"A": 3, "B": 2, "C": 1}[t] for t in hist.columns})


@pytest.mark.parametrize("default,equity_after", [(-1.00, 0.5), (-0.30, 0.85)])
def test_portfolio_books_the_crsp_return_and_holds_cash(default, equity_after):
    crsp = fill(life(1, np.nan), delist((1, "GDR")), dropped_default=default)
    ret = last_row(crsp, 1).delist_return_used
    res = run_portfolio(universe_with_crsp_death(ret), prefer_a, top_n=2,
                        rebalance_every=100, lookback=2, costs=FREE)
    assert res.delist_hits == 1
    assert res.delist_pnl == pytest.approx(0.5 * ret)
    # half the book died and is cash: A's later doubling never reaches equity
    assert res.equity.iloc[-1] == pytest.approx(equity_after)


def test_dead_name_is_not_bought_back_on_its_delisting_day():
    res = run_portfolio(universe_with_crsp_death(-1.0), prefer_a, top_n=2,
                        rebalance_every=1, lookback=2, costs=FREE)
    # rebalancing on D[4] picks B and C; had it bought A back, A's later
    # doubling would show up in equity
    assert res.equity.iloc[-1] == pytest.approx(0.5)
