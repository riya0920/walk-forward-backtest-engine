"""Task 6: extreme jumps, on hand-made tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.crsp import settings
from engine.crsp.jumps import flag_jumps

W = settings.JUMP_WINDOW_DAYS
NO_DIST = pd.DataFrame({"permno": pd.Series(dtype="int64"),
                        "disexdt": pd.Series(dtype="datetime64[ns]"),
                        "distype": pd.Series(dtype=object),
                        "disfacpr": pd.Series(dtype=float)})


def stock(rets, permno=1, vols=None, delist_last=False):
    """One row per business day. rets[0] is the first day's return."""
    n = len(rets)
    df = pd.DataFrame({
        "permno": permno,
        "dlycaldt": pd.bdate_range("2024-01-02", periods=n),
        "dlyret": rets,
        "dlyvol": vols if vols is not None else [1000.0] * n,
        "dlydelflg": "N",
    })
    if delist_last:
        df.loc[n - 1, "dlydelflg"] = "Y"
    return df


def history(size, n=W):
    """A first day with no return, then n returns alternating +size/-size."""
    return [np.nan] + [size if i % 2 == 0 else -size for i in range(n)]


def run(*frames, dist=NO_DIST):
    return flag_jumps(pd.concat(frames, ignore_index=True), dist)


def test_calm_stock_is_flagged_for_a_moderate_jump():
    res = run(stock(history(0.005) + [0.25]))
    last = res.data.iloc[-1]
    assert last["ret_history_days"] == W
    assert last["jump_flag"]
    assert len(res.jump_review) == 1 and res.jump_review.loc[0, "rule"] == "wobble"


def test_wild_stock_is_not_flagged_for_the_same_jump():
    res = run(stock(history(0.10) + [0.25]))
    assert not res.data["jump_flag"].any()
    assert res.jump_review.empty


def test_todays_return_is_not_in_its_own_wobble():
    # Past wobble ~0.02, so 10 x wobble ~0.20 < 0.25: flagged. Had today's 0.25
    # been in its own window the wobble would be ~0.037 and it would pass.
    rets = history(0.02) + [0.25]
    res = run(stock(rets))
    last = res.data.iloc[-1]
    past = pd.Series(rets[-1 - W:-1])
    assert last["ret_wobble"] == pytest.approx(past.std())
    assert last["jump_flag"]
    with_today = pd.Series(rets[-W:]).std()
    assert 0.25 < settings.JUMP_MULTIPLE * with_today   # would not be flagged


def test_big_relative_move_below_the_minimum_is_not_flagged():
    res = run(stock(history(0.005) + [0.15]))     # 30x the wobble but < 20%
    assert not res.data["jump_flag"].any()


def test_new_stock_uses_the_fixed_threshold():
    res = run(stock(history(0.001, n=10) + [0.40, 0.60]))
    flags = res.data["jump_flag"].tolist()
    assert flags[-2:] == [False, True]
    assert res.jump_review["rule"].tolist() == ["new_stock"]
    assert res.data["ret_wobble"].isna().all()


def test_first_day_with_no_return_is_never_flagged():
    res = run(stock([np.nan, 0.01]))
    assert not res.data["jump_flag"].any()
    assert res.data.loc[0, "ret_history_days"] is pd.NA


def test_days_without_a_return_are_skipped_not_counted_as_zero():
    rets = history(0.005)
    rets[30] = np.nan                       # one missing day in the history
    res = run(stock(rets + [0.01, 0.25]))
    last = res.data.iloc[-1]
    assert last["ret_history_days"] == W    # W-1 old returns + 0.01
    past = pd.Series(rets[1:] + [0.01]).dropna()
    assert last["ret_wobble"] == pytest.approx(past.std())


def test_delisting_row_is_skipped():
    res = run(stock(history(0.005) + [-0.90], delist_last=True))
    assert not res.data["jump_flag"].any()
    assert pd.isna(res.data.iloc[-1]["ret_wobble"])


def test_flags_do_not_depend_on_the_future():
    base = history(0.005) + [0.25]
    a = run(stock(base + [0.0] * 5)).data.iloc[:len(base)]
    b = run(stock(base + [-0.24, 3.0, -0.9, 0.5, 0.0])).data.iloc[:len(base)]
    cols = ["ret_history_days", "ret_wobble", "jump_flag"]
    pd.testing.assert_frame_equal(a[cols], b[cols])


def test_next_day_clue_is_only_in_the_review_table():
    res = run(stock(history(0.005) + [0.25, -0.20]))
    for col in ("next_day_ret", "bounced_back", "volume_ratio", "split_today"):
        assert col not in res.data.columns
    row = res.jump_review.loc[0]
    assert row["next_day_ret"] == pytest.approx(-0.20)
    assert row["bounced_back"]


def test_no_bounce_when_the_next_day_goes_the_same_way():
    res = run(stock(history(0.005) + [0.25, 0.05]))
    assert not res.jump_review.loc[0, "bounced_back"]


def test_volume_clue_compares_with_the_past_average_only():
    n = W + 1
    vols = [1000.0] * n + [9000.0]
    res = run(stock(history(0.005) + [0.25], vols=vols))
    row = res.jump_review.loc[0]
    assert row["volume_avg"] == pytest.approx(1000.0)
    assert row["volume_avg_days"] == W
    assert row["volume_ratio"] == pytest.approx(9.0)


def test_split_clue():
    df = stock(history(0.005) + [-0.50])
    split_day = df["dlycaldt"].iloc[-1]
    dist = pd.DataFrame({"permno": [1, 1], "disexdt": [split_day, split_day],
                         "distype": ["FRS", "CD"], "disfacpr": [1.0, 0.0]})
    row = run(df, dist=dist).jump_review.loc[0]
    assert row["split_today"] and row["split_multiple"] == 2.0


def test_stocks_do_not_share_history():
    calm = stock(history(0.005) + [0.25], permno=1)
    wild = stock(history(0.10) + [0.25], permno=2)
    res = run(wild, calm)
    flagged = res.data.loc[res.data["jump_flag"], "permno"].tolist()
    assert flagged == [1]


def test_original_columns_unchanged():
    df = stock(history(0.005) + [0.25])
    res = run(df)
    pd.testing.assert_frame_equal(res.data[df.columns], df)
