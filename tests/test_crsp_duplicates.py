"""Task 3: duplicate daily rows, and the join check.

Hand-made tables only. Stock 1 trades at 10.00 on day 1; day 2 is where the
duplicates are planted.
"""
from __future__ import annotations

import pandas as pd
import pytest

from engine.crsp.checks import DuplicateKeyError, assert_unique_keys
from engine.crsp.duplicates import resolve_duplicates

D1, D2, D3 = pd.Timestamp("2025-03-03"), pd.Timestamp("2025-03-04"), pd.Timestamp("2025-03-05")


def row(date, prc, retx, permno=1, ret=None, vol=1000.0):
    return {"permno": permno, "permco": 100, "dlycaldt": date, "dlyprc": prc,
            "dlyprcflg": "TR", "dlyret": retx if ret is None else ret,
            "dlyretx": retx, "dlyvol": vol, "dlydelflg": "N"}


def frame(*rows):
    return pd.DataFrame(list(rows))


NO_DIST = pd.DataFrame({"permno": pd.Series(dtype="int64"),
                        "disexdt": pd.Series(dtype="datetime64[ns]"),
                        "distype": pd.Series(dtype="object"),
                        "disfacpr": pd.Series(dtype="float64")})


def test_exact_repeat_keeps_one_and_moves_extras():
    daily = frame(row(D1, 10.0, None), row(D2, 10.5, 0.05), row(D2, 10.5, 0.05),
                  row(D2, 10.5, 0.05), row(D3, 10.6, 0.0095))
    r = resolve_duplicates(daily, NO_DIST)
    assert len(r.clean) == 3
    assert (r.clean["dlycaldt"] == D2).sum() == 1
    assert len(r.duplicates) == 2
    assert set(r.duplicates["dup_reason"]) == {"exact_repeat"}
    assert r.clean.loc[r.clean["dlycaldt"] == D2, "dup_status"].item() == "exact_repeat_kept"
    assert r.review.empty


def test_conflict_keeps_the_row_the_previous_price_predicts():
    # 10.00 x (1 + 0.05) = 10.50. The 12.00 row is the bad one.
    daily = frame(row(D1, 10.0, None), row(D2, 12.0, 0.05), row(D2, 10.5, 0.05))
    r = resolve_duplicates(daily, NO_DIST)
    kept = r.clean[r.clean["dlycaldt"] == D2]
    assert kept["dlyprc"].item() == 10.5
    assert kept["dup_status"].item() == "conflict_kept"
    assert r.duplicates["dlyprc"].tolist() == [12.0]
    assert r.duplicates["dup_reason"].tolist() == ["conflict_rejected"]


def test_match_uses_retx_not_ret():
    # A 0.40 dividend: ret = 9%, retx = 5%. Only retx predicts 10.50.
    daily = frame(row(D1, 10.0, None), row(D2, 10.5, 0.05, ret=0.09),
                  row(D2, 10.9, 0.05, ret=0.09))
    r = resolve_duplicates(daily, NO_DIST)
    assert r.clean.loc[r.clean["dlycaldt"] == D2, "dlyprc"].item() == 10.5


def test_within_tolerance_matches_outside_does_not():
    # expected 10.50; 10.54 is 0.38% off (match), 10.60 is 0.95% off (no match)
    daily = frame(row(D1, 10.0, None), row(D2, 10.54, 0.05), row(D2, 10.60, 0.05))
    r = resolve_duplicates(daily, NO_DIST)
    assert r.clean.loc[r.clean["dlycaldt"] == D2, "dlyprc"].item() == 10.54


def test_split_day_adjusts_previous_price():
    # 2-for-1 split on D2 (DisFacPr = 1): 10.00 becomes 5.00, then +2% = 5.10.
    # Without the adjustment both rows would miss; the unsplit 10.20 must lose.
    dist = pd.DataFrame({"permno": [1], "disexdt": [D2], "distype": ["FRS"],
                         "disfacpr": [1.0]})
    daily = frame(row(D1, 10.0, None), row(D2, 5.10, 0.02), row(D2, 10.20, 0.02))
    r = resolve_duplicates(daily, dist)
    assert r.clean.loc[r.clean["dlycaldt"] == D2, "dlyprc"].item() == 5.10
    assert r.duplicates["dlyprc"].tolist() == [10.20]


def test_cash_dividend_is_not_a_split():
    dist = pd.DataFrame({"permno": [1], "disexdt": [D2], "distype": ["CD"],
                         "disfacpr": [0.0]})
    daily = frame(row(D1, 10.0, None), row(D2, 10.5, 0.05), row(D2, 5.25, 0.05))
    r = resolve_duplicates(daily, dist)
    assert r.clean.loc[r.clean["dlycaldt"] == D2, "dlyprc"].item() == 10.5


def test_neither_matches_goes_to_review_and_the_day_is_missing():
    daily = frame(row(D1, 10.0, None), row(D2, 12.0, 0.05), row(D2, 13.0, 0.05),
                  row(D3, 10.6, 0.0095))
    r = resolve_duplicates(daily, NO_DIST)
    assert D2 not in set(r.clean["dlycaldt"])          # missing, not guessed
    assert sorted(r.review["dlyprc"]) == [12.0, 13.0]
    assert set(r.review["dup_reason"]) == {"conflict_unresolved"}
    assert r.duplicates.empty
    assert len(r.clean) == 2                            # other days untouched


def test_both_match_is_also_unresolved():
    daily = frame(row(D1, 10.0, None), row(D2, 10.50, 0.05, vol=1.0),
                  row(D2, 10.51, 0.05, vol=2.0))
    r = resolve_duplicates(daily, NO_DIST)
    assert D2 not in set(r.clean["dlycaldt"])
    assert len(r.review) == 2


def test_no_previous_price_means_no_match():
    # A conflict on the stock's first day has nothing to compare against.
    daily = frame(row(D1, 10.0, None), row(D1, 11.0, None), row(D2, 10.5, 0.05))
    r = resolve_duplicates(daily, NO_DIST)
    assert D1 not in set(r.clean["dlycaldt"])
    assert len(r.review) == 2


def test_other_stocks_are_never_used_as_the_previous_day():
    daily = frame(row(D1, 10.0, None, permno=2),
                  row(D2, 10.5, 0.05, permno=1), row(D2, 12.0, 0.05, permno=1))
    r = resolve_duplicates(daily, NO_DIST)
    assert len(r.review) == 2                           # stock 1 has no day 1


def test_original_columns_are_never_changed():
    daily = frame(row(D1, 10.0, None), row(D2, 12.0, 0.05), row(D2, 10.5, 0.05))
    r = resolve_duplicates(daily, NO_DIST)
    pd.testing.assert_frame_equal(
        r.clean[daily.columns].reset_index(drop=True),
        daily.iloc[[0, 2]].reset_index(drop=True))


# ---- join check ---------------------------------------------------------------

def test_join_check_passes_unique_keys():
    daily = frame(row(D1, 10.0, None), row(D2, 10.5, 0.05))
    assert assert_unique_keys(daily, "test") is daily


def test_join_check_fails_loudly_when_a_join_fans_out():
    daily = frame(row(D1, 10.0, None), row(D2, 10.5, 0.05))
    # Two names rows both "in force" for permno 1: the classic fan-out.
    names = pd.DataFrame({"permno": [1, 1], "ticker": ["OLD", "NEW"]})
    joined = daily.merge(names, on="permno")
    with pytest.raises(DuplicateKeyError, match="after names join: 4 rows"):
        assert_unique_keys(joined, "names join")


def test_join_check_fails_if_key_column_is_missing():
    with pytest.raises(DuplicateKeyError, match="not in the frame"):
        assert_unique_keys(pd.DataFrame({"permno": [1]}), "test")
