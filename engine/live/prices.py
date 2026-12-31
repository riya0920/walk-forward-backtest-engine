"""Turns the free downloads into checked daily returns, one row per permno and day.

  1. match_symbols   which Alpaca symbol is each CRSP stock? Decided by price: the
                     symbol whose closes equal CRSP's over the last month CRSP has.
  2. daily_returns   Alpaca's return with dividends and splits in it. A dividend that
                     Alpaca lists twice is counted once.
  3. compare         every day where Yahoo's return differs by more than SOURCE_GAP, and
                     every day whose dividend may be counted twice and Yahoo cannot say.
  4. the check list  those days go into a file for a person to look at. Their answers
                     are read back, and the old number, the right number and the reason
                     all stay in the file.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..crsp import settings

SPLITS = {"forward_splits": lambda e: e["new_rate"] / e["old_rate"],
          "reverse_splits": lambda e: e["new_rate"] / e["old_rate"],
          "stock_dividends": lambda e: e["rate"]}
CHECK_COLUMNS = ["permno", "symbol", "date", "alpaca_pct", "yahoo_pct", "gap_pct",
                 "why", "right_pct", "reason"]
DIFFERS = "differs from Yahoo"
UNCLEAR = "same amount listed as a regular and a special dividend"
OK = "ok"                       # typed in right_pct when Alpaca's number was right


# ---- 1. which symbol is which stock -------------------------------------------

def spellings(ticker: str, security_name: str = "") -> list[str]:
    """Ways Alpaca may write a CRSP ticker. CRSP leaves the share class out (BRK),
    Alpaca adds it (BRK.B). The class CRSP names comes first."""
    named = re.search(r"\bCOM ([A-Z])\b", security_name or "")
    letters = ([named.group(1)] if named else []) + ["A", "B"]
    return [ticker] + [f"{ticker}.{x}" for x in dict.fromkeys(letters)]


def match_symbols(stocks: pd.DataFrame, crsp_close: pd.DataFrame, fetch) -> pd.DataFrame:
    """`stocks`: permno, ticker, securitynm. `crsp_close`: permno, date, close.
    `fetch(symbols)` returns daily prices with columns symbol, date, close.

    One row per permno with its symbol, or none if no spelling has CRSP's prices.
    A company with several share classes would otherwise get the wrong one silently."""
    stocks = stocks.dropna(subset=["ticker"])
    tries = [(int(p), s, k) for p, t, n in zip(stocks["permno"], stocks["ticker"], stocks["securitynm"])
             for k, s in enumerate(spellings(t, n))]
    tries = pd.DataFrame(tries, columns=["permno", "symbol", "order"])
    first = tries[tries["order"] == 0]
    found = _same_price(first, crsp_close, fetch)
    rest = tries[(tries["order"] > 0) & ~tries["permno"].isin(found["permno"])]
    if len(rest):
        found = pd.concat([found, _same_price(rest, crsp_close, fetch)])
    best = (found.sort_values(["permno", "share", "order"], ascending=[True, False, True])
            .drop_duplicates("permno"))
    twice = best["symbol"].duplicated(keep=False)
    if twice.any():
        raise ValueError(f"one symbol matched two stocks: {best[twice].to_dict('records')}")
    return best[["permno", "symbol"]].reset_index(drop=True)


def _same_price(tries: pd.DataFrame, crsp_close: pd.DataFrame, fetch) -> pd.DataFrame:
    days = crsp_close.groupby("permno")["date"].size().rename("days")
    both = (tries.merge(crsp_close, on="permno")
            .merge(fetch(sorted(set(tries["symbol"]))), on=["symbol", "date"], suffixes=("_crsp", "")))
    both["same"] = (both["close"] / both["close_crsp"] - 1).abs() <= settings.MATCH_TOLERANCE
    share = both.groupby(["permno", "symbol", "order"], as_index=False)["same"].sum()
    share["share"] = share["same"] / share["permno"].map(days)
    return share[share["share"] >= settings.MATCH_SHARE]


def follow(symbols, changes: pd.DataFrame | None, start) -> pd.DataFrame:
    """Every symbol each stock has had since `start`: asked, symbol, first, last."""
    moves: dict[str, list] = {}
    if changes is not None and len(changes):
        for old, new, day in zip(changes["old_symbol"], changes["new_symbol"],
                                 pd.to_datetime(changes["process_date"])):
            moves.setdefault(old, []).append((day, new))
    rows = []
    for asked in symbols:
        now, since = asked, pd.Timestamp(start)
        while True:
            later = sorted(m for m in moves.get(now, []) if m[0] > since and m[1] != now)
            if not later:
                rows.append((asked, now, since, pd.Timestamp.max.normalize()))
                break
            day, new = later[0]
            rows.append((asked, now, since, day - pd.Timedelta(1, "D")))
            now, since = new, day
    return pd.DataFrame(rows, columns=["asked", "symbol", "first", "last"])


# ---- 2. returns ----------------------------------------------------------------

def _by_day(events: dict, kind: str, history: pd.DataFrame) -> pd.DataFrame:
    """One kind of event, under the symbol the stock was asked for by."""
    table = events.get(kind)
    if table is None or not len(table):
        return pd.DataFrame({"asked": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                             "value": pd.Series(dtype=float), "special": pd.Series(dtype=bool)})
    value = SPLITS[kind](table) if kind in SPLITS else table["rate"]
    out = pd.DataFrame({"symbol": table["symbol"], "date": pd.to_datetime(table["ex_date"]),
                        "value": value.astype(float),
                        "special": table["special"].astype(bool) if "special" in table else False})
    out = out.merge(history, on="symbol")
    out = out[(out["date"] >= out["first"]) & (out["date"] <= out["last"])]
    return out[["asked", "date", "value", "special"]]


def splits_of(events: dict, history: pd.DataFrame) -> pd.DataFrame:
    """asked, date, value: how many shares one share became, all kinds of split together."""
    out = pd.concat([_by_day(events, kind, history) for kind in SPLITS])
    return out.groupby(["asked", "date"], as_index=False)["value"].prod()


def doubled_dividends(events: dict, history: pd.DataFrame) -> pd.DataFrame:
    """Days on which Alpaca counts a payment twice: asked, date, cash (counted once).

    Either the very same dividend is listed twice for one day, or a dividend paid in
    shares is listed a second time as if it were cash."""
    cash = _by_day(events, "cash_dividends", history)
    shares = (_by_day(events, "stock_dividends", history)[["asked", "date", "value"]]
              .drop_duplicates().assign(as_shares=True))
    cash = cash.merge(shares, on=["asked", "date", "value"], how="left")
    cash["twice"] = cash.duplicated(["asked", "date", "value", "special"]) | cash["as_shares"].notna()
    out = (cash.assign(real=cash["value"].where(~cash["twice"], 0.0))
           .groupby(["asked", "date"], as_index=False).agg(cash=("real", "sum"), twice=("twice", "any")))
    return out.loc[out["twice"], ["asked", "date", "cash"]].reset_index(drop=True)


def unclear_dividends(events: dict, history: pd.DataFrame) -> pd.DataFrame:
    """Days with the same amount listed once as a regular and once as a special
    dividend: asked, date. In 2025 some companies had really paid both (Ford) and others
    had not (TransDigm), and nothing in the list tells them apart. Alpaca's number is
    kept, and the day goes on the check list."""
    cash = _by_day(events, "cash_dividends", history)
    kinds = cash.groupby(["asked", "date", "value"])["special"].nunique()
    return kinds[kinds > 1].reset_index()[["asked", "date"]].drop_duplicates(ignore_index=True)


def daily_returns(raw: pd.DataFrame, adjusted: pd.DataFrame, events: dict,
                  history: pd.DataFrame) -> pd.DataFrame:
    """`raw` plus `ret` (used), `ret_alpaca` (as Alpaca has it) and `rebuilt` (True
    where a doubled dividend was put right). A stock's first day has no return."""
    out = raw.merge(adjusted[["symbol", "date", "close"]].rename(columns={"close": "_adjusted"}),
                    on=["symbol", "date"], how="left", validate="one_to_one")
    out = out.sort_values(["symbol", "date"]).reset_index(drop=True)
    by = out.groupby("symbol")
    out["ret_alpaca"] = out["_adjusted"] / by["_adjusted"].shift() - 1

    double = doubled_dividends(events, history)
    split = splits_of(events, history)
    out = (out.merge(double.rename(columns={"asked": "symbol"}), on=["symbol", "date"], how="left")
           .merge(split.rename(columns={"asked": "symbol"}), on=["symbol", "date"], how="left"))
    before = out.groupby("symbol")["close"].shift()
    fixed = (out["close"] * out["value"].fillna(1.0) + out["cash"]) / before - 1
    out["rebuilt"] = out["cash"].notna() & fixed.notna()
    out["ret"] = out["ret_alpaca"].where(~out["rebuilt"], fixed)
    return out[["symbol", "date", "open", "close", "volume", "ret", "ret_alpaca", "rebuilt"]]


# ---- 3. Alpaca against Yahoo ----------------------------------------------------

def compare(prices: pd.DataFrame, yahoo: pd.DataFrame,
            unclear: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The days a person must look at, and the symbols Yahoo cannot check.

    A day is listed when the two returns differ by more than SOURCE_GAP, or when it is
    in `unclear` and Yahoo does not confirm Alpaca's number.

    Yahoo may have given an old symbol to another company. So a symbol only counts
    as the same stock if the two sources agree on MATCH_SHARE of its days."""
    both = prices.dropna(subset=["ret"]).merge(yahoo.rename(columns={"ret": "ret_yahoo"}),
                                               on=["symbol", "date"], how="left")
    both["gap"] = (both["ret"] - both["ret_yahoo"]).abs()
    seen = both.dropna(subset=["gap"])
    agree = (seen["gap"] <= settings.MATCH_TOLERANCE).groupby(seen["symbol"]).mean()
    same = set(agree[agree >= settings.MATCH_SHARE].index)
    both.loc[~both["symbol"].isin(same), ["ret_yahoo", "gap"]] = np.nan
    doubt = pd.MultiIndex.from_frame(both[["symbol", "date"]]).isin(
        pd.MultiIndex.from_frame(unclear[["asked", "date"]]))
    doubt &= ~(both["gap"] <= settings.MATCH_TOLERANCE)
    differs = both["gap"] > settings.SOURCE_GAP
    both["why"] = np.where(doubt, UNCLEAR, DIFFERS)
    return both[differs | doubt].reset_index(drop=True), sorted(set(prices["symbol"]) - same)


# ---- 4. the check list -----------------------------------------------------------

def read_answers(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=CHECK_COLUMNS)
    out = pd.read_csv(path, dtype={"right_pct": "string", "reason": "string"})
    out["date"] = pd.to_datetime(out["date"])
    out["right_pct"] = out["right_pct"].str.strip()
    answered = out["right_pct"].notna()
    number = pd.to_numeric(out["right_pct"].str.rstrip("%"), errors="coerce")
    wrong = answered & number.isna() & out["right_pct"].str.lower().ne(OK)
    if wrong.any():
        raise ValueError(f"right_pct must be a number or '{OK}': {out.loc[wrong, 'right_pct'].tolist()}")
    if (answered & out["reason"].isna()).any():
        raise ValueError("every answer on the check list needs a reason")
    return out[CHECK_COLUMNS]


def check_list(off: pd.DataFrame, answers: pd.DataFrame) -> pd.DataFrame:
    """`off` (with a permno column) as the file a person reads, keeping what they
    already answered. An 'ok' was for the number shown then: if Alpaca's number has
    changed since, the day is asked again. An answered day is never dropped."""
    new = pd.DataFrame({"permno": off["permno"].astype(int), "symbol": off["symbol"], "date": off["date"],
                        "alpaca_pct": (100 * off["ret"]).round(3),
                        "yahoo_pct": (100 * off["ret_yahoo"]).round(3),
                        "gap_pct": (100 * off["gap"]).round(3), "why": off["why"]})
    key = ["permno", "date"]
    old = answers[answers["right_pct"].notna()]
    out = new.merge(old[key + ["alpaca_pct", "right_pct", "reason"]], on=key, how="left",
                    suffixes=("", "_then"))
    stale = (out["right_pct"].str.lower().eq(OK).fillna(False).astype(bool)
             & (out["alpaca_pct"] - out["alpaca_pct_then"]).abs().gt(0.001))
    out.loc[stale, ["right_pct", "reason"]] = pd.NA
    gone = old[~pd.MultiIndex.from_frame(old[key]).isin(pd.MultiIndex.from_frame(new[key]))]
    parts = [f for f in (out[CHECK_COLUMNS], gone[CHECK_COLUMNS]) if len(f)]
    out = pd.concat(parts) if parts else out[CHECK_COLUMNS]
    return out.sort_values(["date", "permno"]).reset_index(drop=True)


def save_check_list(table: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    table.to_csv(tmp, index=False, date_format="%Y-%m-%d")
    os.replace(tmp, path)


def use_answers(prices: pd.DataFrame, checks: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Puts the right numbers into `ret`. `ret_alpaca` keeps the old ones. Also says
    how many days are still waiting: above 0, results are "not checked yet"."""
    waiting = int(checks["right_pct"].isna().sum())
    given = checks[checks["right_pct"].notna() & checks["right_pct"].str.lower().ne(OK)]
    right = pd.DataFrame({"permno": given["permno"], "date": given["date"],
                          "_right": pd.to_numeric(given["right_pct"].str.rstrip("%")) / 100})
    out = prices.merge(right, on=["permno", "date"], how="left", validate="many_to_one")
    out["ret"] = np.where(out["_right"].notna(), out["_right"].astype(float), out["ret"])
    return out.drop(columns="_right"), waiting
