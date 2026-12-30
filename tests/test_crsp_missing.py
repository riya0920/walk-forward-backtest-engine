"""Task 5: missing data, gaps and freezing, on hand-made tables."""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine.crsp.missing import fill_missing
from engine.crsp.values import flag_values

CAL = pd.bdate_range("2025-01-02", periods=40)


def stock(prices, permno=1, start=0, flags=None, rets=None):
    """One row per calendar day from CAL[start]; a price of None means the row
    is present but has no price; the string 'skip' means no row at all."""
    recs = []
    for i, p in enumerate(prices):
        if p == "skip":
            continue
        recs.append({"permno": permno, "dlycaldt": CAL[start + i],
                     "dlyprc": np.nan if p is None else p,
                     "dlyprcflg": (flags or {}).get(i, "TR" if p is not None else "MP"),
                     "dlyret": (rets or {}).get(i, 0.0 if i else np.nan),
                     "dlydelflg": "N"})
    return pd.DataFrame(recs)


def run(*frames):
    daily = pd.concat(frames, ignore_index=True)
    return fill_missing(flag_values(daily), calendar=CAL)


def test_three_day_gap_is_filled_from_the_past_and_not_tradable():
    out = run(stock([10, 11, None, None, None, 12]))
    gap = out.iloc[2:5]
    assert gap["value_price"].tolist() == [11, 11, 11]
    assert gap["gap_days"].tolist() == [1, 2, 3]
    assert not gap["can_trade"].any()
    assert not gap["frozen"].any()
    assert out.iloc[5]["value_price"] == 12 and out.iloc[5]["can_trade"]


def test_fifteen_day_gap_freezes_after_ten_days_and_unfreezes():
    out = run(stock([20] + [None] * 15 + [25, 26]))
    gap = out.iloc[1:16]
    assert gap["gap_days"].tolist() == list(range(1, 16))
    assert not gap["frozen"].iloc[:10].any()       # days 1..10: ordinary gap
    assert gap["frozen"].iloc[10:].all()           # days 11..15: frozen
    assert (gap["value_price"] == 20).all()        # last price kept throughout
    assert not gap["can_trade"].any()
    back = out.iloc[16]
    assert not back["frozen"] and back["can_trade"] and back["value_price"] == 25


def test_frozen_on_day_eleven_does_not_depend_on_how_the_gap_ends():
    """Same first 11 gap days, different futures: identical flags up to then."""
    short = run(stock([20] + [None] * 11 + [21] * 5))
    long_ = run(stock([20] + [None] * 30))
    cols = ["gap_days", "frozen", "value_price", "can_trade"]
    pd.testing.assert_frame_equal(short[cols].iloc[:12], long_[cols].iloc[:12])


def test_first_day_return_stays_blank_and_nothing_before_it():
    out = run(stock([50, 51], start=5))
    assert len(out) == 2                           # no rows before day 5
    first = out.iloc[0]
    assert first["first_row"] and pd.isna(first["dlyret"])
    assert first["value_price"] == 50 and first["can_trade"]
    assert not first["day_missing"]


def test_missing_first_days_are_not_filled_from_later():
    out = run(stock([None, None, 30]))
    assert out["value_price"].iloc[:2].isna().all()
    assert out["value_price"].iloc[2] == 30


def test_day_with_no_row_is_added_and_counts_as_missing():
    out = run(stock([10, "skip", "skip", 13]))
    assert out["row_added"].tolist() == [False, True, True, False]
    assert out["gap_days"].tolist() == [0, 1, 2, 0]
    assert out["value_price"].tolist() == [10, 10, 10, 13]


def test_no_trade_day_with_a_price_ends_a_gap_and_is_not_tradable():
    out = run(stock([10, None, 10.4, None, 11], flags={2: "BA"}))
    assert out["gap_days"].tolist() == [0, 1, 0, 1, 0]
    assert out["value_price"].tolist() == [10, 10, 10.4, 10.4, 11]
    assert not out["can_trade"].iloc[2]


def test_nt_and_su_count_as_missing_even_with_a_price():
    out = run(stock([10, 10.5, 10.6, 11], flags={1: "NT", 2: "SU"}))
    assert out["day_missing"].tolist() == [False, True, True, False]
    assert out["value_price"].tolist() == [10, 10, 10, 11]


def test_forward_fill_never_crosses_stocks():
    a = stock([10, 11, 12], permno=1)
    b = stock([None, None, 99], permno=2)
    out = run(a, b)
    assert out[out.permno == 2]["value_price"].iloc[:2].isna().all()


def test_original_columns_are_never_changed():
    daily = flag_values(stock([10, None, 12]))
    out = fill_missing(daily, calendar=CAL)
    pd.testing.assert_frame_equal(out[daily.columns], daily)
