"""The survivors-only comparison, on small made-up tables."""
from __future__ import annotations

import pandas as pd

import run_crsp_survivors as rs
from engine.cross_section import Past
from tests.test_walkforward import day, make


def test_a_survivor_has_a_real_price_on_the_last_day():
    last = pd.DataFrame({"permno": [1, 2, 3, 4], "dlyprc": [10.0, -10.0, 0.0, 5.0],
                         "delisted": [False, False, True, False],
                         "day_missing": [False, False, False, True]})
    assert rs.survivors(last) == [1, 2]     # 2 did not trade that day but has a quote


def test_only_takes_out_the_others_and_keeps_the_real_list():
    real = {"2005-03": [5, 3, 9], "2005-04": [9, 4]}
    assert rs.only(real, [3, 9]) == {"2005-03": [3, 9], "2005-04": [9]}
    assert real["2005-03"] == [5, 3, 9]


def test_hold_all_is_every_living_stock_on_next_months_list():
    m = make(end="2002-12-31", members=lambda month, p: p <= 6 or month.month == 7,
             dead={2: (pd.Timestamp("2002-05-15"), -1.0)})
    past = Past(m)
    got = rs.HoldAll().target(past, day(past, "2002-05-31"), ())
    assert set(got) == {1, 3, 4, 5, 6} and abs(sum(got.values()) - 1) < 1e-12
    assert len(rs.HoldAll().target(past, day(past, "2002-06-28"), ())) == 29   # July's list
