"""Duplicate daily rows (task 3). Runs before every other cleaning step.

Three cases, in this order:

1. EXACT REPEAT: the same row, every column identical, more than once. One
   copy stays; the extras move to the `duplicates` table (reason
   'exact_repeat').
2. CONFLICT, ONE MATCH: the same permno and date with different values. The
   row kept is the one whose price matches what the previous trading day
   predicts:

       expected = previous price / split multiple x (1 + DlyRetx)

   DlyRetx, not DlyRet: DlyRet includes the dividend, so on an ex-dividend day
   it would predict a price higher than the true one by the dividend. The
   split multiple is (1 + DisFacPr) from the distributions file on that date
   (DisType FRS; several on one day multiply), and 1 on any other day: a 2:1
   split halves the price with no loss to the holder. A row "matches" when
   its DlyPrc is within DUPLICATE_PRICE_TOLERANCE of `expected`. The other
   rows move to `duplicates` (reason 'conflict_rejected').
3. CONFLICT, NO SINGLE MATCH: no row matches, or more than one does, or the
   previous day has no single usable price to compare against. Every row for
   that permno and date moves to the `review` table and NO row is kept, so
   the day is missing; task 5 then treats it like any other missing day.

"Previous trading day" is the permno's immediately preceding date in the
file. Nothing later than the day itself is ever looked at.

No column is changed. Kept rows gain one column, `dup_status`:
'unique', 'exact_repeat_kept' or 'conflict_kept'.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import codes, settings
from .checks import KEY, assert_unique_keys

DATE = "dlycaldt"


@dataclass
class DuplicateResult:
    clean: pd.DataFrame        # one row per permno and date
    duplicates: pd.DataFrame   # rows removed in cases 1 and 2, with `dup_reason`
    review: pd.DataFrame       # case 3: every row of each unresolved conflict


def split_multiples(dist: pd.DataFrame) -> pd.DataFrame:
    """(permno, dlycaldt, split_multiple) for every split day, where the
    multiple is the product of (1 + DisFacPr) over that day's splits."""
    s = dist[dist["distype"].isin(codes.SPLIT_DISTYPES)]
    s = s.assign(_m=1.0 + s["disfacpr"].astype(float))
    out = (s.groupby(["permno", "disexdt"], as_index=False)["_m"].prod()
           .rename(columns={"disexdt": DATE, "_m": "split_multiple"}))
    return out


def resolve_duplicates(daily: pd.DataFrame, dist: pd.DataFrame,
                       tolerance: float = settings.DUPLICATE_PRICE_TOLERANCE
                       ) -> DuplicateResult:
    df = daily.reset_index(drop=True)

    # ---- case 1: exact repeats ---------------------------------------------
    exact_extra = df.duplicated(keep="first")
    removed = [df[exact_extra].assign(dup_reason="exact_repeat")]
    had_repeat = df[exact_extra].drop_duplicates()
    df = df[~exact_extra]

    # ---- cases 2 and 3: same permno and date, different values --------------
    conflict = df.duplicated(list(KEY), keep=False)
    unique, conf = df[~conflict], df[conflict]

    review = conf.iloc[0:0]
    kept = conf.iloc[0:0]
    if len(conf):
        conf = _expected_prices(df, unique, conf, dist)
        dev = (conf["dlyprc"] - conf["expected_price"]).abs()
        conf["price_matches"] = (dev <= tolerance * conf["expected_price"].abs()).fillna(False)
        n_match = conf.groupby(list(KEY))["price_matches"].transform("sum")
        winner = (n_match == 1) & conf["price_matches"]
        resolved = n_match == 1

        kept = conf[winner][daily.columns]
        removed.append(conf[resolved & ~winner][daily.columns]
                       .assign(dup_reason="conflict_rejected"))
        review = conf[~resolved].assign(dup_reason="conflict_unresolved")

    status = pd.Series("unique", index=unique.index)
    if len(had_repeat):
        hit = unique.merge(had_repeat, how="left", indicator=True)["_merge"].eq("both")
        status[hit.to_numpy()] = "exact_repeat_kept"
    clean = pd.concat([unique.assign(dup_status=status),
                       kept.assign(dup_status="conflict_kept")])
    clean = clean.sort_values(list(KEY)).reset_index(drop=True)
    assert_unique_keys(clean, "duplicate resolution")

    duplicates = pd.concat(removed, ignore_index=True)
    return DuplicateResult(clean=clean, duplicates=duplicates,
                           review=review.reset_index(drop=True))


def _expected_prices(df, unique, conf, dist) -> pd.DataFrame:
    """Attach the previous trading day's single price, the split multiple and
    the expected price to each conflicting row."""
    days = df[list(KEY)].drop_duplicates().sort_values(list(KEY))
    days["prev_date"] = days.groupby("permno")[DATE].shift(1)
    conf = conf.merge(days, on=list(KEY), how="left")

    prev = unique[["permno", DATE, "dlyprc"]].rename(
        columns={DATE: "prev_date", "dlyprc": "prev_price"})
    conf = conf.merge(prev, on=["permno", "prev_date"], how="left")
    conf.loc[conf["prev_price"] <= 0, "prev_price"] = np.nan   # 0 is no price

    conf = conf.merge(split_multiples(dist), on=list(KEY), how="left")
    conf["split_multiple"] = conf["split_multiple"].fillna(1.0)
    conf["expected_price"] = (conf["prev_price"] / conf["split_multiple"]
                              * (1.0 + conf["dlyretx"]))
    return conf
