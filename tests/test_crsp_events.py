"""Task 7: events table and the return-rebuild check, on hand-made tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.crsp import settings
from engine.crsp.checks import DuplicateKeyError
from engine.crsp.events import build_events, check_return_rebuild

D = pd.bdate_range("2025-06-02", periods=10)      # Mon 2 June .. Fri 13 June


def dist(*rows):
    cols = ["permno", "disexdt", "distype", "disfacpr", "disdivamt"]
    return pd.DataFrame(list(rows), columns=cols)


NO_DIST = dist()


def daily(prices, rets, permno=1, start=0, delist=()):
    n = len(prices)
    return pd.DataFrame({
        "permno": permno, "dlycaldt": D[start:start + n],
        "dlyprc": prices, "dlyret": rets,
        "dlydelflg": ["Y" if i in delist else "N" for i in range(n)],
    })


def status(res):
    return res.checked["rebuild_status"].tolist()


# ---- events table -------------------------------------------------------------

def test_events_table_one_row_per_stock_and_day():
    ev = build_events(dist(
        (1, D[3], "FRS", 1.0, 0.0),        # 2:1 split
        (1, D[3], "FRS", 0.5, 0.0),        # and a 3:2 the same day
        (1, D[3], "CD", 0.0, 0.25),
        (1, D[3], "SD", 0.0, 1.00),
        (2, D[4], "CD", 0.0, 0.10),
        (2, D[5], "SP", 0.3, np.nan),      # spin-off
        (3, D[5], "N/A", 0.0, 0.0),        # unknown rights: not an event
    ))
    assert list(ev.columns[:4]) == ["permno", "exdt", "split_factor",
                                    "cash_dividend_per_share"]
    a = ev[ev.permno == 1].iloc[0]
    assert a.split_factor == pytest.approx(2.5) and a.cash_dividend_per_share == pytest.approx(1.25)
    b = ev[(ev.permno == 2) & (ev.exdt == D[4])].iloc[0]
    assert b.split_factor == 1.0 and not b.security_payment
    assert ev[(ev.permno == 2) & (ev.exdt == D[5])].iloc[0].security_payment
    assert 3 not in ev.permno.tolist()


def test_same_day_splits_are_added():
    # stock dividends of 18.5% and 2.5%: 1.21 shares, not 1.185 x 1.025
    ev = build_events(dist((1, D[1], "FRS", 0.185, np.nan), (1, D[1], "FRS", 0.025, np.nan)))
    assert ev.split_factor.iloc[0] == pytest.approx(1.21)
    assert check_return_rebuild(daily([100, 100], [np.nan, 0.21]), ev).passed()


def test_splits_with_different_ex_dates_still_multiply():
    # Saturday and Sunday ex-dates both land on Monday: 2 x 1.5 = 3 shares
    ev = build_events(dist((1, pd.Timestamp("2025-06-07"), "FRS", 1.0, np.nan),
                           (1, pd.Timestamp("2025-06-08"), "FRS", 0.5, np.nan)))
    assert check_return_rebuild(daily([90, 30], [np.nan, 0.0], start=4), ev).passed()


def test_partial_buyback_pays_only_for_the_part_bought():
    # a quarter of each share bought at 120: 0.75 x 100 + 0.25 x 120 = 105
    ev = build_events(dist((1, D[1], "CP", -0.25, 120.0)))
    assert ev.split_factor.iloc[0] == pytest.approx(0.75)
    assert ev.cash_dividend_per_share.iloc[0] == pytest.approx(30.0)
    assert check_return_rebuild(daily([100, 100], [np.nan, 0.05]), ev).passed()


def test_a_cash_payment_for_the_whole_share_is_not_a_partial_buyback():
    ev = build_events(dist((1, D[1], "CP", -1.0, 120.0), (2, D[1], "CP", 0.3, 24.0)))
    assert ev.split_factor.tolist() == [1.0, 1.0]
    assert ev.cash_dividend_per_share.tolist() == [120.0, 24.0]


def test_every_cash_type_counts():
    ev = build_events(dist(*[(1, D[1], t, 0.0, 1.0) for t in ("CD", "SD", "CG", "ROC", "CP")]))
    assert ev.cash_dividend_per_share.iloc[0] == pytest.approx(5.0)


# ---- rebuild check ----------------------------------------------------------------

def test_ordinary_day_matches():
    res = check_return_rebuild(daily([100, 102], [np.nan, 0.02]), build_events(NO_DIST))
    assert status(res) == ["no_compare", "match"] and res.passed()


def test_dividend_day_matches_because_ret_includes_the_dividend():
    ev = build_events(dist((1, D[1], "CD", 0.0, 1.0)))
    res = check_return_rebuild(daily([100, 100], [np.nan, 0.01]), ev)
    assert status(res)[1] == "match"


def test_split_day_matches_and_is_caught_without_the_split():
    prices, rets = [100, 51], [np.nan, 0.02]          # 2:1 split, then up 2%
    ev = build_events(dist((1, D[1], "FRS", 1.0, 0.0)))
    assert check_return_rebuild(daily(prices, rets), ev).passed()
    bad = check_return_rebuild(daily(prices, rets), build_events(NO_DIST))
    assert not bad.passed()
    assert bad.mismatches["rebuild_diff"].iloc[0] == pytest.approx((51 / 100 - 1) - 0.02)


def test_split_and_dividend_same_day():
    # 2:1 split and 0.50 per OLD share: (51 x 2 + 0.5) / 100 - 1 = 0.025
    ev = build_events(dist((1, D[1], "FRS", 1.0, 0.0), (1, D[1], "CD", 0.0, 0.5)))
    assert check_return_rebuild(daily([100, 51], [np.nan, 0.025]), ev).passed()


def test_weekend_ex_date_belongs_to_the_next_priced_day():
    # D[4] is Friday 6 June, D[5] Monday 9 June; ex-date Saturday 7 June
    ev = build_events(dist((1, pd.Timestamp("2025-06-07"), "CD", 0.0, 2.0)))
    res = check_return_rebuild(daily([100, 100], [np.nan, 0.02], start=4), ev)
    assert status(res)[1] == "match"


def test_missing_day_compares_with_the_last_price_before_it():
    res = check_return_rebuild(daily([100, np.nan, 110], [np.nan, np.nan, 0.10]),
                               build_events(NO_DIST))
    assert status(res) == ["no_compare", "no_compare", "match"]


def test_security_payment_day_cannot_be_rebuilt():
    ev = build_events(dist((1, D[1], "SP", 0.2, np.nan)))
    res = check_return_rebuild(daily([100, 80], [np.nan, 0.05]), ev)
    assert status(res)[1] == "cant_rebuild" and res.passed()


def test_delisting_row_is_not_checked():
    res = check_return_rebuild(daily([100, 101, 0], [np.nan, 0.01, -0.4], delist=(2,)),
                               build_events(NO_DIST))
    assert len(res.checked) == 2 and res.passed()


def test_tolerance():
    tol = settings.REBUILD_TOLERANCE
    ok = check_return_rebuild(daily([100, 102], [np.nan, 0.02 + tol * 0.9]), build_events(NO_DIST))
    off = check_return_rebuild(daily([100, 102], [np.nan, 0.02 + tol * 1.1]), build_events(NO_DIST))
    assert ok.passed() and not off.passed()


def test_no_trade_negative_price_uses_its_size():
    res = check_return_rebuild(daily([100, -102], [np.nan, 0.02]), build_events(NO_DIST))
    assert res.passed() and status(res)[1] == "match"


def test_previous_price_never_comes_from_another_stock():
    a = daily([100], [np.nan], permno=1)
    b = daily([50], [0.0], permno=2, start=1)
    res = check_return_rebuild(pd.concat([a, b]), build_events(NO_DIST))
    assert status(res) == ["no_compare", "no_compare"]


def test_events_join_check_fails_loudly_on_a_repeated_event_key():
    ev = build_events(dist((1, D[1], "CD", 0.0, 1.0)))
    with pytest.raises(DuplicateKeyError):
        check_return_rebuild(pd.concat([daily([100, 100], [np.nan, 0.01])] * 2),
                             ev)


def test_nullable_crsp_types_work():
    d = daily([100, 102, np.nan], [np.nan, 0.02, np.nan]).astype(
        {"dlyprc": "Float64", "dlyret": "Float64"})
    res = check_return_rebuild(d, build_events(NO_DIST))
    assert status(res) == ["no_compare", "match", "no_compare"]
