"""The monthly top-500 list, made from free prices and SEC share counts.

The same rule as engine/crsp/universe_picker.py: the list for a month comes from the last
trading day of the month before. A stock's size is its price times its shares, a company's
is the sum over its listed classes, and the 500 biggest are kept, each through its biggest
class.

Only a report filed on or before that day is used, and the newest one wins. If the shares
were split after they were counted, the count is adjusted.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..crsp import settings
from ..crsp.universe_picker import OUT_COLS


def number_new_companies(found: pd.DataFrame, known: pd.DataFrame | None = None) -> pd.DataFrame:
    """A temporary number for each new company, in the order they started trading.
    `found`: security, symbol, cik, name, first_day. Numbers given before (`known`) never
    change, even if the company's symbol does: `security` is Compustat's own number.

    These are the only stocks not tracked by a CRSP number. The real one goes next to it,
    in `permno_crsp`, when CRSP has it."""
    columns = ["permno", "permco", "security", "symbol", "cik", "name", "first_day", "permno_crsp"]
    if known is None:
        known = pd.DataFrame(columns=columns)
    symbol = found.set_index("security")["symbol"]
    known = known.assign(symbol=known["security"].map(symbol).fillna(known["symbol"]))
    new = found[~found["security"].isin(known["security"])].sort_values(["first_day", "symbol"])
    start = max([settings.FIRST_TEMPORARY_NUMBER - 1, *known["permno"]]) + 1
    new = new.assign(permno=np.arange(start, start + len(new)), permno_crsp=pd.NA)
    # one company can start with two share classes
    new["permco"] = new.groupby("cik")["permno"].transform("min")
    parts = [f for f in (known, new[columns]) if len(f)]
    return pd.concat(parts, ignore_index=True) if parts else known


def choose_class(stock, cover: pd.DataFrame) -> str | None:
    """Which class name on a report's cover is this stock?

    `stock`: symbol, securitynm and shares (CRSP's count on the last day it has, or none
    for a new company). `cover`: member, symbol, shares of one report.

    If one class has CRSP's number of shares, it is that one. Otherwise by trading
    symbol, then by the class letter in CRSP's name, then the plain common stock, then
    class A."""
    if len(cover) == 1:
        return cover["member"].iloc[0]
    bare = lambda s: re.sub(r"[^A-Z]", "", s.upper())
    name = stock.securitynm if isinstance(stock.securitynm, str) else ""     # a new company has none
    if pd.notna(stock.shares):
        gap = (cover["shares"] / stock.shares - 1).abs()
        near = cover[gap <= settings.SHARE_TOLERANCE]
        if len(near):
            return near.loc[gap[near.index].idxmin(), "member"]
    by_symbol = cover[cover["symbol"].map(bare).eq(bare(stock.symbol)) & cover["symbol"].ne("")]
    if by_symbol["member"].nunique() == 1:
        return by_symbol["member"].iloc[0]
    letter = re.search(r"\bCOM ([A-Z])\b", name)
    for wanted in ([rf"Class{letter.group(1)}"] if letter else []) + [r"^CommonStockMember$", "ClassA"]:
        hit = cover[cover["member"].str.contains(wanted, regex=True)]
        if hit["member"].nunique() == 1:
            return hit["member"].iloc[0]
    return None


def stock_counts(stocks: pd.DataFrame, links: pd.DataFrame, counts: pd.DataFrame,
                 reports: pd.DataFrame, base_day) -> pd.DataFrame:
    """permno, filed, counted, shares: every count of each stock.

    `stocks`: permno, symbol, securitynm, shares. A class name found on the last report
    before `base_day`, where CRSP's own count can confirm it, is kept for later reports.

    A new company also has `first_day`. A count from before that is left out: it can be an
    empty company's, set up to become the new one."""
    base_day, rows = pd.Timestamp(base_day), []
    ciks = links.groupby("permno")["cik"].agg(set)
    quick, full = dict(list(counts.groupby("cik"))), dict(list(reports.groupby("cik")))
    for stock in stocks.itertuples():
        for cik in ciks.get(stock.permno, ()):
            if cik in quick:
                rows += [(stock.permno, r.filed, r.counted, r.shares) for r in quick[cik].itertuples()]
            if cik not in full:
                continue
            covers = {day: g for day, g in full[cik].groupby("filed")}
            before = [d for d in covers if d <= base_day]
            first = max(before) if before else min(covers)
            settled = choose_class(stock, covers[first])
            for day, cover in covers.items():
                now = settled if settled in set(cover["member"]) else choose_class(
                    stock._replace(shares=np.nan), cover)
                if now is not None:
                    r = cover[cover["member"] == now].iloc[-1]
                    rows.append((stock.permno, day, r["counted"], r["shares"]))
    out = pd.DataFrame(rows, columns=["permno", "filed", "counted", "shares"])
    if "first_day" in stocks:
        out = out[~(out["counted"] < out["permno"].map(stocks.set_index("permno")["first_day"]))]
    return out.sort_values(["permno", "filed", "counted"]).drop_duplicates(["permno", "filed"], keep="last")


def drop_typos(counts: pd.DataFrame, last_known: pd.Series, splits: pd.DataFrame,
               day) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leaves out counts that cannot be right, and returns them too. Some companies file
    81 trillion shares where they mean 81 million.

    Each count is compared with the last good one, with the splits in between, and at
    first with CRSP's (`last_known`, on `day`). A new company has no first one."""
    each_split = {p: list(zip(g["date"], g["value"])) for p, g in splits.groupby("permno")}

    def grew(permno, then, now):
        out = 1.0
        for date, value in each_split.get(permno, ()):
            if then < date <= now:
                out *= value
            elif now < date <= then:
                out /= value
        return out

    good = []
    for permno, rows in counts.sort_values(["permno", "filed"]).groupby("permno"):
        last = (pd.Timestamp(day), last_known.get(permno, np.nan))
        for r in rows.itertuples():
            times = r.shares / (last[1] * grew(permno, last[0], r.counted))
            fine = r.shares > 0 and not (times > settings.SHARE_JUMP_LIMIT or times < 1 / settings.SHARE_JUMP_LIMIT)
            if fine:
                last = (r.counted, r.shares)
                good.append(r.Index)
    keep = counts.index.isin(good)
    return counts[keep], counts[~keep]


def has_gap(filed: pd.Series, days) -> bool:
    """True if on any of `days` the newest report found is too old to be the newest one
    there is. Then the full reports are read."""
    return any(not ((filed <= d) & (filed >= d - pd.Timedelta(settings.REPORT_MAX_AGE_DAYS, "D"))).any()
               for d in days)


def shares_on(day, counts: pd.DataFrame, splits: pd.DataFrame) -> pd.Series:
    """Each stock's shares as known at the close of `day`. `splits`: permno, date, value."""
    day = pd.Timestamp(day)
    last = counts[counts["filed"] <= day].drop_duplicates("permno", keep="last").set_index("permno")
    since = splits.merge(last["counted"], left_on="permno", right_index=True)
    since = since[(since["date"] > since["counted"]) & (since["date"] <= day)]
    since = since.reset_index(drop=True)
    return last["shares"] * since.groupby("permno")["value"].prod().reindex(last.index).fillna(1.0)


def make_list(day, close: pd.Series, shares: pd.Series, company: pd.Series,
              size: int = settings.UNIVERSE_SIZE) -> pd.DataFrame:
    """The list for the month after `day`. `close`, `shares` and `company` (permco) are
    per permno. Sizes are in thousands of dollars, as CRSP's are."""
    each = (close * shares / 1000).dropna()
    each = pd.DataFrame({"permno": each.index, "_size": each.to_numpy(),
                         "permco": company.reindex(each.index).to_numpy()})
    each = each[each["_size"] > 0]
    top = (each.sort_values(["permco", "_size", "permno"], ascending=[True, False, True])
           .drop_duplicates("permco")[["permco", "permno"]])
    out = (each.groupby("permco", as_index=False)["_size"].sum()
           .rename(columns={"_size": "company_size"}).merge(top, on="permco", validate="one_to_one")
           .sort_values(["company_size", "permco"], ascending=[False, True]).head(size))
    out["rank"] = np.arange(1, len(out) + 1)
    out["month"] = (pd.Timestamp(day).to_period("M") + 1).start_time
    return out[OUT_COLS].astype({"permno": int, "permco": int}).reset_index(drop=True)
