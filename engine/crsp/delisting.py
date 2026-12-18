"""Dead companies (task 8).

In CIZ every delisting already has its own daily row: DlyDelFlg 'Y', dated
DelDlyDt (the trading day after the last trade), and its DlyRet IS the
delisting return (equal to StkDelists.DelRet in 6,068 of 6,068 delistings
checked since 2015). So the return is NOT applied a second time here. This
step only fills the gap when CRSP has no return, and it does so in a NEW
column; DlyRet itself is never changed.

What kind of delisting it was comes from StkDelists.DelActionType, which
carries the hundreds digit of the old 3-digit DLSTCD (see codes.py):

    MER  Merger        old 200s    bought or merged    -> MISSING_DELIST_RETURN_MERGED
    GEX  Exchange      old 300s    bought or merged    -> MISSING_DELIST_RETURN_MERGED
    GLI  Liquidation   old 400s    dropped or shut     -> MISSING_DELIST_RETURN_DROPPED
    GDR  Dropped       old 500s    dropped or shut     -> MISSING_DELIST_RETURN_DROPPED
    LOS, N/A, or no StkDelists record: not mapped.

A missing return on an unmapped delisting stops the pipeline (no rule was
agreed for it). An unmapped delisting WITH a return needs no rule and passes.

Added columns, on the delisting row only (False / NaN elsewhere):

  delisted             this row is the delisting event; there is no later
                       price for this permno
  delist_type          'merged', 'dropped' or 'unmapped'
  delist_ret_missing   CRSP has no delisting return
  delist_return_used   DlyRet if present, else the default for delist_type

Rerun with another default, e.g. -0.30 for dropped stocks:

    fill_delisting_returns(daily, delist, dropped_default=-0.30)

The portfolio (engine/portfolio.py) books `delist_return_used` on the
delisting row and the position becomes cash.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import codes, settings
from .checks import KEY, assert_unique_keys

DATE = "dlycaldt"


class UnmappedDelistingError(ValueError):
    """A delisting with no return and no agreed rule for its kind."""


def fill_delisting_returns(daily: pd.DataFrame, delist: pd.DataFrame,
                           dropped_default: float = settings.MISSING_DELIST_RETURN_DROPPED,
                           merged_default: float = settings.MISSING_DELIST_RETURN_MERGED
                           ) -> pd.DataFrame:
    kinds = (delist[["permno", "deldlydt", "delactiontype"]]
             .drop_duplicates()
             .rename(columns={"deldlydt": DATE}))
    out = daily.merge(kinds, on=list(KEY), how="left")
    assert_unique_keys(out, "delisting join (task 8)")

    row = out["dlydelflg"].eq(codes.DELISTING_ROW_FLAG).to_numpy(bool)
    action = out["delactiontype"]
    kind = np.select([action.isin(codes.DELIST_MERGED_ACTIONS).to_numpy(bool),
                      action.isin(codes.DELIST_DROPPED_ACTIONS).to_numpy(bool)],
                     ["merged", "dropped"], default="unmapped")
    ret = out["dlyret"].astype(float)
    missing = row & ret.isna().to_numpy(bool)

    bad = missing & (kind == "unmapped")
    if bad.any():
        sample = out.loc[bad, list(KEY) + ["delactiontype"]].head(5).to_dict("records")
        raise UnmappedDelistingError(
            f"{int(bad.sum())} delisting(s) have no return and a kind with no "
            f"agreed rule (DelActionType not MER/GEX/GLI/GDR): {sample}")

    default = np.where(kind == "merged", merged_default, dropped_default)
    out = out.drop(columns="delactiontype")
    out["delisted"] = row
    out["delist_type"] = pd.Series(kind, index=out.index).where(row)
    out["delist_ret_missing"] = missing
    out["delist_return_used"] = ret.where(~missing, default).where(row)
    return out
