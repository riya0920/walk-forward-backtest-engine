"""Missing data (task 5). Runs after task 4.

Trading days come from the calendar: every date on which any security in the
daily file has a row. For each permno the panel runs from its FIRST row to
its LAST row. Nothing is added before the first row (no rows before a stock
starts, no filling) or after the last (task 8 handles delistings).

A day is MISSING when it has no usable price: no CRSP row that day (a row is
added, `row_added`), DlyPrc empty or 0, or DlyPrcFlg NT (not tracked) or SU
(no description in CRSP's flag table; in 2025 every SU row is a run of
consecutive days with no price, volume or return, which looks like a trading
suspension). A no-trade day WITH a price (BA) is not missing: it ends a gap
like any other priced day. The delisting row is exempt.

Added columns (no original column changes):

  row_added    trading day inside the stock's life with no CRSP row
  first_row    the stock's first row. Its return is often empty; that is
               normal and it stays empty. It is never read as a loss.
  day_missing  no usable price today
  gap_days     consecutive missing trading days up to and including today
  value_price  today's price, or the last known price of the SAME permno
               (forward fill only: a later price is never used)
  frozen       gap_days > MAX_GAP_DAYS. Decided day by day from the past: on
               day 3 of what turns into a 15-day gap nobody knows yet that it
               will last 15 days, so days 1..MAX_GAP_DAYS are an ordinary gap
               and only the days after that are frozen. The first priced day
               unfreezes the stock.
  can_trade    today has a usable price, is not a no-trade day and is not the
               delisting row
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import codes, settings
from .checks import KEY, assert_unique_keys

DATE = "dlycaldt"


def trading_calendar(daily: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(np.sort(daily[DATE].unique()))


def fill_missing(daily: pd.DataFrame, calendar: pd.DatetimeIndex | None = None,
                 max_gap_days: int = settings.MAX_GAP_DAYS) -> pd.DataFrame:
    cal = trading_calendar(daily) if calendar is None else pd.DatetimeIndex(calendar)
    df = daily.sort_values(list(KEY)).reset_index(drop=True)

    # ---- every trading day from each stock's first row to its last ----------
    span = df.groupby("permno")[DATE].agg(["min", "max"])
    lo = cal.searchsorted(span["min"].to_numpy(), side="left")
    hi = cal.searchsorted(span["max"].to_numpy(), side="right")
    grid = pd.DataFrame({
        "permno": np.repeat(span.index.to_numpy(), hi - lo),
        DATE: np.concatenate([cal[a:b] for a, b in zip(lo, hi)]) if len(span) else [],
    })
    out = grid.merge(df, on=list(KEY), how="left", indicator=True)
    assert_unique_keys(out, "calendar join (task 5)")
    out["row_added"] = out.pop("_merge").eq("left_only")
    for col in ("delisting_row", "no_trade", "ret_error"):
        out[col] = out[col].astype("boolean").fillna(False).astype(bool)
    out["price_missing"] = out["price_missing"].astype("boolean").fillna(True).astype(bool)

    # ---- missing days and how long the gap has lasted ------------------------
    deli = out["delisting_row"]
    out["first_row"] = out.groupby("permno").cumcount().eq(0)
    out["day_missing"] = ~deli & (out["price"].isna()
                                  | out["dlyprcflg"].isin(codes.MISSING_PRICE_FLAGS))
    block = (~out["day_missing"]).astype(int).groupby(out["permno"]).cumsum()
    out["gap_days"] = (out["day_missing"].astype(int)
                       .groupby([out["permno"], block]).cumsum())

    # ---- value from the past only, within the same permno --------------------
    known = out["price"].where(~out["day_missing"] & ~deli)
    out["value_price"] = known.groupby(out["permno"]).ffill().where(~deli)
    out["frozen"] = out["gap_days"] > max_gap_days
    out["can_trade"] = ~out["day_missing"] & ~out["no_trade"] & ~deli
    return out
