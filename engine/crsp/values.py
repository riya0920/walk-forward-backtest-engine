"""Negative and impossible values (task 4). Runs after duplicates.

Adds five columns and changes none:

  delisting_row  DlyDelFlg = 'Y': the extra row CIZ adds for a delisting. It is
                 a delisting event, not a trading day, so it is EXEMPT from
                 this task and from task 5: its other four columns below are
                 False / empty and are not evaluated. Its DlyRet is the
                 delisting return (task 8).
  no_trade       The day cannot be traded. Set FIRST, before `price`:
                 DlyPrcFlg 'BA' (the price is a bid/ask average, not a trade;
                 the legacy file showed this as a negative price), or a
                 negative DlyPrc should one ever appear (none in 2025).
  price          abs(DlyPrc). A no-trade day keeps its price here: it is a
                 valid value for marking a position, just not one anyone could
                 have traded at. A no-trade day WITH a price is therefore not
                 missing and does not count toward the task 5 gap.
  price_missing  No usable price: DlyPrc empty or 0.
  ret_error      DlyRet below -100%, which is impossible: a shareholder cannot
                 lose more than the stock. Flagged, value kept.

A negative return is ordinary and gets no column.
"""
from __future__ import annotations

import pandas as pd

from . import codes


def flag_values(daily: pd.DataFrame) -> pd.DataFrame:
    out = daily.copy()
    deli = out["dlydelflg"].eq(codes.DELISTING_ROW_FLAG)
    ordinary = ~deli
    prc = out["dlyprc"]

    out["delisting_row"] = deli
    # 1. no-trade first, then the price
    out["no_trade"] = ordinary & (out["dlyprcflg"].isin(codes.NO_TRADE_PRICE_FLAGS)
                                  | prc.lt(0))
    out["price"] = prc.abs().where(ordinary)
    # 2. a price of 0 is no price
    out["price_missing"] = ordinary & (prc.isna() | prc.eq(0))
    # 3. negative returns: nothing to do
    # 4. below -100% is an error
    out["ret_error"] = ordinary & out["dlyret"].lt(-1.0)
    return out
