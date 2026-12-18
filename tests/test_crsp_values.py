"""Task 4: negative and impossible values, on hand-made rows."""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine.crsp.values import flag_values


def rows(*specs):
    """spec: (prc, flag, ret, delflg)"""
    return pd.DataFrame([
        {"permno": 1, "dlycaldt": pd.Timestamp("2025-03-03") + pd.Timedelta(days=i),
         "dlyprc": p, "dlyprcflg": f, "dlyret": r, "dlydelflg": d}
        for i, (p, f, r, d) in enumerate(specs)])


def test_bid_ask_day_is_no_trade_but_keeps_its_price():
    out = flag_values(rows((10.25, "BA", 0.01, "N")))
    assert out["no_trade"].item()
    assert out["price"].item() == 10.25
    assert not out["price_missing"].item()   # so it does not count toward a gap


def test_negative_price_sets_no_trade_then_takes_the_absolute_value():
    out = flag_values(rows((-10.25, "TR", 0.01, "N")))
    assert out["no_trade"].item()
    assert out["price"].item() == 10.25
    assert out["dlyprc"].item() == -10.25    # original untouched


def test_price_of_zero_is_missing():
    out = flag_values(rows((0.0, "TR", np.nan, "N"), (np.nan, "MP", np.nan, "N")))
    assert out["price_missing"].tolist() == [True, True]


def test_negative_return_is_normal():
    out = flag_values(rows((5.0, "TR", -0.60, "N")))
    assert not out["ret_error"].item()
    assert not out["no_trade"].item()


def test_return_below_minus_100_percent_is_flagged_and_kept():
    out = flag_values(rows((5.0, "TR", -1.20, "N")))
    assert out["ret_error"].item()
    assert out["dlyret"].item() == -1.20


def test_ordinary_trade_raises_no_flag():
    out = flag_values(rows((5.0, "TR", 0.02, "N")))
    assert not out[["no_trade", "price_missing", "ret_error", "delisting_row"]].any(axis=None)
    assert out["price"].item() == 5.0


def test_delisting_row_with_price_zero_is_exempt():
    # CIZ's extra delisting row: DlyPrc 0, flag DA, DlyRet = the delisting return.
    out = flag_values(rows((0.0, "DA", 0.18, "Y")))
    assert out["delisting_row"].item()
    assert not out["price_missing"].item()
    assert not out["no_trade"].item()
    assert pd.isna(out["price"].item())      # never usable as a price
    assert out["dlyret"].item() == 0.18


def test_no_original_column_is_changed():
    daily = rows((-3.0, "BA", -1.5, "N"), (0.0, "DA", 0.1, "Y"), (4.0, "TR", 0.0, "N"))
    out = flag_values(daily)
    pd.testing.assert_frame_equal(out[daily.columns], daily)
