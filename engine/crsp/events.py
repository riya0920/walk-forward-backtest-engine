"""Splits and dividends (task 7).

The events table has one row per permno and ex-date:

  permno, exdt
  split_factor              shares held afterwards per share held before:
                            1 + the sum of DisFacPr over that day's splits
                            (DisType FRS) and partial buybacks; 1.0 on a day
                            with neither. A 2:1 split is 2.0: the holder has
                            twice the shares.
  cash_dividend_per_share   sum of DisDivAmt over that day's cash payments
                            (DisType CD, SD, CG, ROC, CP), per share held the
                            day before; a partial buyback counts only for the
                            part of the share it bought
  security_payment          True when the day also pays in other securities
                            (DisType SP: spin-off, merger shares, rights)

Same-day splits are ADDED, not multiplied, because each one is stated per share
held before the day: stock dividends of 18.5% and 2.5% give 1.21 shares. Splits
with different ex-dates do multiply.

A partial buyback is a CP row with DisFacPr between -1 and 0: the company buys
back that part of every share. At -0.3364 and $85, a holder keeps 0.6636 of a
share and gets 0.3364 x $85 in cash.

Both rules reproduce DlyRet on every such day in 2000-2025, but there are only
three: two days with two stock dividends, and one partial buyback.

DlyRet (`ret`) stays as it is. It is CRSP's total return: price change PLUS
every distribution, already split-adjusted. It is the column to rank on.

!!! NEVER USE `ret` AND ADD DIVIDEND CASH FOR THE SAME POSITION. `ret` already
!!! contains the dividend. A position that earns `ret` AND is credited
!!! cash_dividend_per_share x shares is paid the dividend twice. Use one or the
!!! other: either value the position with `ret`, or hold shares, adjust them
!!! by split_factor, value them at the price and book the cash separately.

The rebuild check confirms the events table and the prices tell the same
story as `ret`:

  rebuilt = (price today x split_factor + cash_dividend_per_share)
            / previous price - 1

Events dated on a day with no price (a weekend, a missing day) belong to the
stock's next priced day, which is the day the holder first sees them. Each
priced row gets a `rebuild_status`:

  match          |rebuilt - DlyRet| <= REBUILD_TOLERANCE
  mismatch       the difference is larger: reported for review
  cant_rebuild   a security payment happened: its value is not in this data
  no_compare     no DlyRet, or no earlier price for this permno

The delisting row (DlyDelFlg 'Y') is not checked: its return is the
delisting return (task 8).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import codes, settings
from .checks import KEY, assert_unique_keys

DATE = "dlycaldt"
EVENT_KEY = ("permno", "exdt")


def build_events(dist: pd.DataFrame) -> pd.DataFrame:
    d = dist.rename(columns={"disexdt": "exdt"})
    split = d["distype"].isin(codes.SPLIT_DISTYPES)
    cash = d["distype"].isin(codes.CASH_DISTYPES)
    sec = d["distype"].isin(codes.SECURITY_PAYMENT_DISTYPES)
    factor = d["disfacpr"].astype(float).fillna(0.0)
    buyback = d["distype"].isin(codes.BUYBACK_DISTYPES) & factor.gt(-1.0) & factor.lt(0.0)
    paid_on = (-factor).where(buyback, 1.0)      # the part of the share the cash is for
    d = pd.DataFrame({
        "permno": d["permno"], "exdt": d["exdt"],
        "_factor": factor.where(split | buyback, 0.0),
        "_cash": (d["disdivamt"].astype(float).fillna(0.0) * paid_on).where(cash, 0.0),
        "_sec": sec,
    })[split | cash | sec]
    out = (d.groupby(list(EVENT_KEY), as_index=False)
           .agg(split_factor=("_factor", "sum"),
                cash_dividend_per_share=("_cash", "sum"),
                security_payment=("_sec", "any")))
    out["split_factor"] += 1.0
    return assert_unique_keys(out, "events build (task 7)", keys=EVENT_KEY)


@dataclass
class RebuildResult:
    checked: pd.DataFrame      # every non-delisting row with its rebuilt return
    mismatches: pd.DataFrame   # rows with rebuild_status 'mismatch'

    def passed(self) -> bool:
        return self.mismatches.empty


def check_return_rebuild(daily: pd.DataFrame, events: pd.DataFrame,
                         tolerance: float = settings.REBUILD_TOLERANCE
                         ) -> RebuildResult:
    cols = list(KEY) + ["dlyprc", "dlyret"]
    df = daily.loc[daily["dlydelflg"].ne(codes.DELISTING_ROW_FLAG), cols]
    df = df.sort_values(list(KEY)).reset_index(drop=True)
    # plain floats: CRSP's nullable Float64 would give NA instead of False below
    size = df["dlyprc"].astype(float).abs()
    price = size.where(size > 0)

    # ---- attach each event to the stock's first priced day on or after it ---
    priced = df.loc[price.notna(), list(KEY)].sort_values(DATE)
    # same date and id types on both sides (an empty events table has none)
    ev = events.astype({"exdt": priced[DATE].dtype,
                        "permno": priced["permno"].dtype}).sort_values("exdt")
    on = pd.merge_asof(ev, priced.rename(columns={DATE: "_day"}),
                       left_on="exdt", right_on="_day", by="permno",
                       direction="forward")
    on = on.dropna(subset=["_day"])
    per_day = (on.groupby(["permno", "_day"], as_index=False)
               .agg(split_factor=("split_factor", "prod"),
                    cash_dividend_per_share=("cash_dividend_per_share", "sum"),
                    security_payment=("security_payment", "any"))
               .rename(columns={"_day": DATE}))
    df = df.merge(per_day, on=list(KEY), how="left")
    assert_unique_keys(df, "events join (task 7)")
    price = price.set_axis(df.index)    # left join keeps the row order
    df["split_factor"] = df["split_factor"].fillna(1.0)
    df["cash_dividend_per_share"] = df["cash_dividend_per_share"].fillna(0.0)
    df["security_payment"] = df["security_payment"].astype("boolean").fillna(False).astype(bool)

    # ---- previous priced day of the same permno -------------------------------
    df["prev_price"] = (price.where(price.notna()).groupby(df["permno"]).ffill()
                        .groupby(df["permno"]).shift(1))
    df["ret_rebuilt"] = ((price * df["split_factor"] + df["cash_dividend_per_share"])
                         / df["prev_price"] - 1.0)
    ret = df["dlyret"].astype(float)
    df["rebuild_diff"] = df["ret_rebuilt"] - ret

    comparable = (df["ret_rebuilt"].notna() & ret.notna()).to_numpy(bool)
    close = (df["rebuild_diff"].abs() <= tolerance).to_numpy(bool)
    df["rebuild_status"] = np.select(
        [~comparable, df["security_payment"].to_numpy(bool), close],
        ["no_compare", "cant_rebuild", "match"], default="mismatch")
    mism = df[df["rebuild_status"].eq("mismatch")].reset_index(drop=True)
    return RebuildResult(checked=df, mismatches=mism)
