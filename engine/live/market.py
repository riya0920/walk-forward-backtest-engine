"""Puts the free year behind the CRSP history, in the shape the portfolio engine reads.

  1. leavers    the companies whose prices stop: were they bought, or removed, and what
                did a shareholder get?
  2. join       CRSP up to the last day it was known, then the free prices. The strategies
                and the engine see one market and are not changed.
"""
from __future__ import annotations

import pandas as pd

from ..crsp import settings, tbill
from ..crsp.jumps import flag_jumps
from ..crsp.market import COLUMNS, DATE, SPY, Market, build_market
from ..crsp.store import load_clean, stored_calendar

BOUGHT, REMOVED, UNKNOWN = "bought", "removed", "unknown"
LEAVER_COLUMNS = ["permno", "symbol", "last_day", "date", "kind", "cash", "buyer", "buyer_shares",
                  "buyer_price", "return_used", "terms_found"]


def _deals(events: dict) -> pd.DataFrame:
    """Every buyout and removal: symbol, day, kind, cash and buyer's shares per share."""
    parts = []
    for name, table in events.items():
        if name in ("cash_mergers", "stock_mergers", "stock_and_cash_mergers") and len(table):
            each = lambda c: table[c].astype(float) if c in table else 0.0
            old = table["acquiree_rate"].astype(float) if "acquiree_rate" in table else 1.0
            cash = each("rate") if name == "cash_mergers" else each("cash_rate")
            parts.append(pd.DataFrame({
                "symbol": table["acquiree_symbol"], "day": pd.to_datetime(table["effective_date"]),
                "kind": BOUGHT, "cash": cash / old, "buyer_shares": each("acquirer_rate") / old,
                "buyer": table.get("acquirer_symbol")}))
        elif name == "worthless_removals" and len(table):
            parts.append(pd.DataFrame({"symbol": table["symbol"], "day": pd.to_datetime(table["process_date"]),
                                       "kind": REMOVED, "cash": 0.0, "buyer_shares": 0.0, "buyer": None}))
    columns = ["symbol", "day", "kind", "cash", "buyer_shares", "buyer"]
    return pd.concat(parts, ignore_index=True)[columns] if parts else pd.DataFrame(columns=columns)


def leavers(prices: pd.DataFrame, days: pd.DatetimeIndex, events: dict, history: pd.DataFrame,
            buyer_close) -> pd.DataFrame:
    """One row for each stock whose prices stop before the last day.

    `prices`: permno, symbol, date, close. `history`: from prices.follow. `date` is the
    next trading day, when the shareholder is paid, as in CRSP.
    `buyer_close(symbol, date)` is the buyer's close that day, or None if unknown.

    Cash and shares follow the deal, the shares at the buyer's close on the day of payment.
    That gives CRSP's own return in every 2025 deal that was tried. If a part of the
    payment has no price, the terms count as not found. Without terms: MISSING_DELIST_RETURN_MERGED for a
    company that was bought, MISSING_DELIST_RETURN_DROPPED for one that was removed. If
    neither is on record nothing is booked, and the engine's rule for a holding with no
    price applies: after MAX_GAP_DAYS it is closed at its last price."""
    days, deals = pd.DatetimeIndex(days), _deals(events)
    last = prices.sort_values("date").groupby(["permno", "symbol"], as_index=False)[["date", "close"]].last()
    last_symbol = history.drop_duplicates("asked", keep="last").set_index("asked")["symbol"]
    rows = []
    for r in last[last["date"] < days.max()].itertuples():
        paid = days[days > r.date][0]
        names = {r.symbol, last_symbol.get(r.symbol, r.symbol)}
        mine = deals[deals["symbol"].isin(names) & (deals["day"] >= r.date)
                     & (deals["day"] <= r.date + pd.Timedelta(settings.DEAL_WINDOW_DAYS, "D"))]
        # a deal that was listed twice is one deal; a buyout comes before a removal
        mine = mine.sort_values(["kind", "day"]).assign(known=mine["buyer"].notna())
        row = dict(permno=int(r.permno), symbol=r.symbol, last_day=r.date, date=paid, kind=UNKNOWN,
                   cash=0.0, buyer=None, buyer_shares=0.0, buyer_price=None, return_used=None, terms_found=False)
        if len(mine):
            deal = mine[mine["kind"] == mine["kind"].iloc[0]].sort_values("known", ascending=False, kind="stable").iloc[0]
            row |= dict(kind=deal["kind"], cash=float(deal["cash"]), buyer=deal["buyer"],
                        buyer_shares=float(deal["buyer_shares"]))
            if deal["kind"] == REMOVED:
                row["return_used"] = settings.MISSING_DELIST_RETURN_DROPPED
            else:
                price = buyer_close(deal["buyer"], paid) if row["buyer_shares"] else 0.0
                worth = None if price is None else row["cash"] + row["buyer_shares"] * price
                row["buyer_price"] = price if row["buyer_shares"] else None
                row["terms_found"] = bool(worth)
                row["return_used"] = worth / r.close - 1 if worth else settings.MISSING_DELIST_RETURN_MERGED
        rows.append(row)
    return pd.DataFrame(rows, columns=LEAVER_COLUMNS)


def as_crsp_rows(prices: pd.DataFrame, gone: pd.DataFrame, before: pd.DataFrame) -> pd.DataFrame:
    """The free prices as rows of cleaned CRSP data. `before`: the CRSP rows just before
    them, so a jump is judged against the same past returns as always."""
    free = pd.DataFrame({"permno": prices["permno"].astype(int), DATE: prices["date"],
                         "dlyopen": prices["open"].astype(float), "dlyprc": prices["close"].astype(float),
                         "dlyret": prices["ret"].astype(float), "dlyvol": prices["volume"].astype(float)})
    known = before.loc[~before["delisted"].astype(bool), ["permno", DATE, "dlyret", "dlyvol"]].astype(
        {"dlyret": float, "dlyvol": float})
    both = pd.concat([known, free[known.columns]], ignore_index=True).assign(dlydelflg="N")
    no_events = pd.DataFrame({"permno": pd.Series(dtype=int), "disexdt": pd.Series(dtype="datetime64[ns]"),
                              "distype": pd.Series(dtype=str), "disfacpr": pd.Series(dtype=float)})
    jumps = flag_jumps(both, no_events).data[["permno", DATE, "jump_flag"]]
    free = free.merge(jumps, on=["permno", DATE], how="left", validate="one_to_one").assign(
        day_missing=False, delisted=False, delist_return_used=float("nan"))
    ends = gone.dropna(subset=["return_used"])
    ends = pd.DataFrame({"permno": ends["permno"].astype(int), DATE: ends["date"], "day_missing": False,
                         "jump_flag": False, "delisted": True, "delist_return_used": ends["return_used"].astype(float)})
    return pd.concat([free, ends], ignore_index=True) if len(ends) else free


def join(prices: pd.DataFrame, gone: pd.DataFrame, lists: pd.DataFrame, spy: pd.DataFrame,
         store, first_day, tbill_dir) -> Market:
    """The whole market: CRSP before `first_day`, free data from it on.

    `lists`: this year's monthly lists. `spy`: date, open, close, ret. `tbill_dir`: where
    the Treasury bill rates up to this year were saved (tbill.download)."""
    year = pd.Timestamp(first_day).year
    years = list(range(pd.Timestamp(settings.START_DATE).year, year))
    older = pd.concat([pd.read_parquet(store / "universe" / f"universe_{y}.parquet") for y in years])
    universe = pd.concat([older[older["month"] < pd.Timestamp(first_day)], lists], ignore_index=True)
    ids = sorted({int(p) for p in universe["permno"]} | {SPY})
    past = load_clean(store, years, columns=["permno", DATE, *COLUMNS], permnos=ids)
    is_spy = past["permno"].eq(SPY)
    past_spy = past[is_spy].set_index(DATE)[["dlyopen", "dlyprc", "dlyret"]].astype(float)
    past = past[~is_spy]
    recent = past[past[DATE] >= pd.Timestamp(first_day) - pd.Timedelta(3 * settings.JUMP_WINDOW_DAYS, "D")]
    free = as_crsp_rows(prices[prices["permno"].isin(ids)], gone[gone["permno"].isin(ids)], recent)
    daily = pd.concat([past, free[past.columns]], ignore_index=True)
    calendar = stored_calendar(store, years).append(pd.DatetimeIndex(spy["date"])).sort_values()
    both_spy = pd.concat([past_spy.set_axis(["open", "close", "ret"], axis=1),
                          spy.set_index("date")[["open", "close", "ret"]]])
    return build_market(daily, universe, calendar, tbill.load(calendar, tbill_dir), both_spy)
