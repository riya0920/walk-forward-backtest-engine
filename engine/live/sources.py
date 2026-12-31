"""Downloads daily prices and company events from Alpaca, and prices from Yahoo.

THE DATE LOCK. Nothing after `settings.LIVE_OPEN_UNTIL` is ever asked for. Every
request goes through `check_open`, which stops the run instead.

The Alpaca keys come from the environment variables APCA_API_KEY_ID and
APCA_API_SECRET_KEY. They are never printed and never written in this repo.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from ..crsp import settings

BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
EVENTS_URL = "https://data.alpaca.markets/v1/corporate-actions"
BAR_COLUMNS = ["symbol", "date", "open", "close", "volume"]
BATCH = 100                     # symbols per request
AT_ONCE = 3                     # requests at the same time; Alpaca allows 200 a minute
TRIES = 6


class LockedError(RuntimeError):
    """A date that has not been opened yet was asked for."""


def check_open(end) -> str:
    """The date as text, or an error if it is still locked."""
    end = pd.Timestamp(end)
    if end > pd.Timestamp(settings.LIVE_OPEN_UNTIL):
        raise LockedError(f"{end.date()} is locked: only days up to "
                          f"{settings.LIVE_OPEN_UNTIL} are open")
    return str(end.date())


def _saved(name: str) -> str:
    """An environment variable. On Windows a newly saved one is not seen by programs
    that were already open, so the saved copy is read too."""
    value = os.environ.get(name)
    if not value and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                value = winreg.QueryValueEx(key, name)[0]
        except FileNotFoundError:
            pass
    if not value:
        raise RuntimeError(f"the environment variable {name} is not set")
    return value.strip()


def _get(url: str, query: dict) -> dict:
    """One Alpaca request. Waits and tries again when the free limit is reached or
    the connection drops; any other error stops the run."""
    request = urllib.request.Request(
        url + "?" + urllib.parse.urlencode(query),
        headers={"APCA-API-KEY-ID": _saved("APCA_API_KEY_ID"),
                 "APCA-API-SECRET-KEY": _saved("APCA_API_SECRET_KEY")})
    for attempt in range(TRIES):
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                return json.load(reply)
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise RuntimeError(f"Alpaca refused the request ({e.code}): "
                                   f"{e.read().decode(errors='replace')[:200]}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Alpaca did not answer after {TRIES} tries")


def _pages(url: str, query: dict):
    token = None
    while True:
        reply = _get(url, query | ({"page_token": token} if token else {}))
        yield reply
        token = reply.get("next_page_token")
        if not token:
            return


def bars(symbols, start, end, asof, adjusted: bool = False) -> pd.DataFrame:
    """Daily prices of the whole US market, one row per symbol and day.

    `asof`: the day the symbols are taken from. A company that changes its symbol
    later is still followed, and keeps the symbol it was asked for by.
    `adjusted`: closes corrected for splits, dividends and spin-offs. Only their
    day-to-day change means anything, so nothing but returns is taken from them."""
    end, symbols = check_open(end), sorted(set(symbols))

    def batch(i):
        rows = []
        query = dict(symbols=",".join(symbols[i:i + BATCH]), timeframe="1Day", start=str(start),
                     end=end, asof=str(asof), feed="sip", limit=10000,
                     adjustment="all" if adjusted else "raw")
        for page in _pages(BARS_URL, query):
            for symbol, days in (page.get("bars") or {}).items():
                rows += [(symbol, d["t"][:10], d["o"], d["c"], d["v"]) for d in days]
        return rows

    with ThreadPoolExecutor(AT_ONCE) as pool:
        rows = [r for part in pool.map(batch, range(0, len(symbols), BATCH)) for r in part]
    out = pd.DataFrame(rows, columns=BAR_COLUMNS)
    out["date"] = pd.to_datetime(out["date"])
    return out


KINDS = ("cash_dividend", "stock_dividend", "forward_split", "reverse_split", "name_change",
         "cash_merger", "stock_merger", "stock_and_cash_merger", "worthless_removal")


def events(start, end, kinds=KINDS) -> dict[str, pd.DataFrame]:
    """Alpaca's list of dividends, splits, symbol changes, buyouts and removals: one
    table per kind."""
    query = dict(types=",".join(kinds), start=str(start), end=check_open(end), limit=1000)
    found: dict[str, list] = {}
    for page in _pages(EVENTS_URL, query):
        for kind, rows in page["corporate_actions"].items():
            found.setdefault(kind, []).extend(rows)
    return {kind: pd.DataFrame(rows) for kind, rows in found.items()}


def yahoo_returns(symbols, start, end) -> pd.DataFrame:
    """Daily returns from Yahoo, dividends and splits included: symbol, date, ret.
    Yahoo knows a company only by today's symbol, and drops many that have left."""
    stop = pd.Timestamp(check_open(end)) + pd.Timedelta(1, "D")     # Yahoo leaves out the last day
    import logging
    import yfinance as yf
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)    # it prints every miss
    names = {s.replace(".", "-"): s for s in sorted(set(symbols))}
    asked, parts = list(names), []
    for i in range(0, len(asked), BATCH):
        got = yf.download(asked[i:i + BATCH], start=str(start), end=str(stop.date()),
                          auto_adjust=False, progress=False, threads=8, timeout=20)
        if len(got):
            parts.append(got["Adj Close"])
    if not parts:
        return pd.DataFrame(columns=["symbol", "date", "ret"])
    close = pd.concat(parts, axis=1)
    close.index = pd.DatetimeIndex(close.index).tz_localize(None)
    close = close[close.index < stop]
    out = close.apply(lambda c: c.dropna().pct_change()).rename_axis("date").reset_index()
    out = out.melt("date", var_name="symbol", value_name="ret").dropna()
    out["symbol"] = out["symbol"].map(names)
    return out[["symbol", "date", "ret"]].reset_index(drop=True)
