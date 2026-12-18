"""Extreme jumps (task 6). Flag only: no return or price is changed.

A return is suspicious when it is huge compared with how much this stock
usually moves. "Usual wobble" is the standard deviation of the stock's past
JUMP_WINDOW_DAYS returns, NOT counting today, so a giant move can never hide
itself by inflating its own yardstick. The past returns are the stock's
previous rows that have a return (DlyRet); days with no return (missing days,
the first day) are skipped, not counted as zero.

  enough history (>= JUMP_WINDOW_DAYS past returns):
      flag if |ret| > JUMP_MULTIPLE x wobble  AND  |ret| > JUMP_MIN_MOVE
  less history (a new stock):
      flag if |ret| > NEW_STOCK_JUMP

The delisting row (DlyDelFlg 'Y') is skipped: its return is the delisting
return, which task 8 handles. It is also left out of later days' wobble.

Two outputs:

* `data`: the input with three added columns, all built from today and the
  past only, so the engine may read them:
      ret_history_days   past returns available before today
      ret_wobble         std of the past JUMP_WINDOW_DAYS returns (NaN if fewer)
      jump_flag          the rule above
* `jump_review`: one row per flagged day, for a human. It carries clues:
      split_today, split_multiple   a split (DisType FRS) on that date
      volume_avg, volume_avg_days   mean volume over the past JUMP_WINDOW_DAYS
                                    rows with a volume, not counting today
                                    (fewer days if the stock is new)
      volume_ratio                  today's volume / volume_avg
      next_day_ret, bounced_back    the next row's return, and whether it went
                                    the opposite way

    !!! next_day_ret and bounced_back use TOMORROW's data. They exist only in
    !!! the human review table and are never added to `data`. The engine must
    !!! never read them: a backtest that did would be peeking into the future.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import codes, settings
from .checks import KEY, assert_unique_keys
from .duplicates import split_multiples

DATE = "dlycaldt"


@dataclass
class JumpResult:
    data: pd.DataFrame          # input + ret_history_days, ret_wobble, jump_flag
    jump_review: pd.DataFrame   # flagged days with clues (includes future clues)


def _past_rolling(values: pd.Series, permno: pd.Series, window: int,
                  stat: str, min_periods: int) -> pd.Series:
    """Rolling `stat` over the previous `window` values of the same permno,
    today excluded. `values` holds only rows that count (no NaN)."""
    rolled = (values.groupby(permno).rolling(window, min_periods=min_periods)
              .agg(stat).reset_index(level=0, drop=True))
    # the window ending YESTERDAY is the window that excludes today
    return rolled.groupby(permno).shift(1)


def flag_jumps(daily: pd.DataFrame, dist: pd.DataFrame,
               window: int = settings.JUMP_WINDOW_DAYS,
               multiple: float = settings.JUMP_MULTIPLE,
               min_move: float = settings.JUMP_MIN_MOVE,
               new_stock_jump: float = settings.NEW_STOCK_JUMP) -> JumpResult:
    df = daily.sort_values(list(KEY)).reset_index(drop=True)
    delisting = df["dlydelflg"].eq(codes.DELISTING_ROW_FLAG)

    # ---- wobble from past returns only -----------------------------------
    has_ret = df["dlyret"].notna() & ~delisting
    r = df.loc[has_ret, "dlyret"].astype(float)
    p = df.loc[has_ret, "permno"]
    history = r.groupby(p).cumcount()                  # past returns before today
    wobble = _past_rolling(r, p, window, "std", window)

    big = r.abs() > multiple * wobble
    flag = np.where(history >= window,
                    big & (r.abs() > min_move),
                    r.abs() > new_stock_jump)

    df["ret_history_days"] = pd.Series(history, dtype="Int64").reindex(df.index)
    df["ret_wobble"] = wobble.reindex(df.index)
    df["jump_flag"] = pd.Series(flag, index=r.index, dtype=bool).reindex(
        df.index, fill_value=False).astype(bool)

    return JumpResult(data=df, jump_review=_review(df, dist, window))


def _review(df: pd.DataFrame, dist: pd.DataFrame, window: int) -> pd.DataFrame:
    """Clues for each flagged day. Built on a copy: nothing here goes back
    into the engine's data."""
    c = df[list(KEY) + ["dlyret", "dlyvol", "ret_history_days", "ret_wobble",
                        "jump_flag"]].copy()

    # volume compared with its past average (today excluded)
    has_vol = c["dlyvol"].notna()
    v = c.loc[has_vol, "dlyvol"].astype(float)
    vp = c.loc[has_vol, "permno"]
    c["volume_avg"] = _past_rolling(v, vp, window, "mean", 1).reindex(c.index)
    c["volume_avg_days"] = _past_rolling(v, vp, window, "count", 1).reindex(c.index)
    c["volume_ratio"] = c["dlyvol"] / c["volume_avg"].where(c["volume_avg"] > 0)

    # FUTURE DATA, review only: the stock's next row
    c["next_day_ret"] = c.groupby("permno")["dlyret"].shift(-1)
    known = c["dlyret"].notna() & c["next_day_ret"].notna()
    c["bounced_back"] = (np.sign(c["next_day_ret"]) == -np.sign(c["dlyret"])) \
        .where(known).astype("boolean")

    out = c[c["jump_flag"]].drop(columns="jump_flag")
    out.insert(3, "rule", np.where(out["ret_history_days"] >= window,
                                   "wobble", "new_stock"))
    splits = split_multiples(dist)
    out = out.merge(splits, on=list(KEY), how="left")
    assert_unique_keys(out, "split clue join (task 6)")
    out["split_today"] = out["split_multiple"].notna()
    return out.reset_index(drop=True)
