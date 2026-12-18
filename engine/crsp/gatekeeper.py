"""The gatekeeper (task 10): the only door between the clean CRSP data and the
engine.

One object holds the clean daily data (after tasks 3-9). It has a clock,
`today`, and everything it hands out is a COPY cut off at today: rows dated
after today do not come out of it, and asking for a date after today raises
LookAheadError. Changing a copy never changes the data inside.

The timing rule:

  * Decisions are made at today's close. `close()` gives today's closing price
    (and `history()` everything up to and including today).
  * Trades happen at tomorrow's open (DlyOpen, the CIZ name for openprc). That
    price is not visible today: `open(tomorrow)` raises, and tomorrow's row is
    not in `history()`. Only after `advance()` moves the clock to tomorrow does
    `open()` return it.
  * Names, tickers and industry codes come from the row of the date asked for,
    i.e. the name in force that day (task 9), never today's name projected back
    or a later name projected forward.

The clock only moves forward. Moving it back would let the same run see a
"future" it already saw, so `move_to` an earlier date raises.

Columns built from tomorrow's data never enter this object: the jump review's
next-day clues live only in the separate review table (task 6).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import LookAheadError
from .checks import KEY, assert_unique_keys

DATE = "dlycaldt"
NAME_COLS = ("ticker", "issuernm", "securitynm", "primaryexch", "siccd",
             "sharetype", "securitytype", "securitysubtype", "usincflg",
             "issuertype")


class Gatekeeper:
    __slots__ = ("_data", "_dates", "_calendar", "_today")

    def __init__(self, data: pd.DataFrame, today=None):
        assert_unique_keys(data, "gatekeeper load (task 10)")
        # its own copy, sorted by date so a cut-off is one slice
        self._data = data.sort_values([DATE, "permno"]).reset_index(drop=True).copy(deep=True)
        self._dates = self._data[DATE].to_numpy()
        self._calendar = pd.DatetimeIndex(np.unique(self._dates))
        if not len(self._calendar):
            raise ValueError("gatekeeper needs at least one row")
        self._today = self._calendar[0]
        if today is not None:
            self.move_to(today)

    # ---- the clock -----------------------------------------------------------
    @property
    def today(self) -> pd.Timestamp:
        return self._today

    @property
    def calendar_so_far(self) -> pd.DatetimeIndex:
        """Trading days up to and including today."""
        return self._calendar[: self._calendar.searchsorted(self._today, "right")].copy()

    def advance(self) -> pd.Timestamp:
        """Move to the next trading day."""
        i = self._calendar.searchsorted(self._today, "right")
        if i >= len(self._calendar):
            raise LookAheadError(f"{self._today.date()} is the last day in the data")
        self._today = self._calendar[i]
        return self._today

    def move_to(self, date) -> pd.Timestamp:
        """Move forward to `date` (or the last trading day on or before it)."""
        date = pd.Timestamp(date)
        if date < self._today:
            raise ValueError(f"the clock only moves forward: today is "
                             f"{self._today.date()}, asked for {date.date()}")
        i = self._calendar.searchsorted(date, "right") - 1
        self._today = self._calendar[max(i, 0)]
        return self._today

    # ---- data, cut off at today ----------------------------------------------
    def _check(self, date) -> pd.Timestamp:
        date = self._today if date is None else pd.Timestamp(date)
        if date > self._today:
            raise LookAheadError(f"asked for {date.date()}, but today is "
                                 f"{self._today.date()}: that data does not exist yet")
        return date

    def history(self, start=None, end=None, columns=None) -> pd.DataFrame:
        """A copy of every row from `start` to `end` (default: today)."""
        end = self._check(end)
        hi = np.searchsorted(self._dates, np.datetime64(end), "right")
        lo = 0 if start is None else np.searchsorted(self._dates,
                                                    np.datetime64(pd.Timestamp(start)), "left")
        part = self._data.iloc[lo:hi]
        if columns is not None:
            part = part[list(dict.fromkeys(["permno", DATE, *columns]))]
        return part.copy(deep=True).reset_index(drop=True)

    def on(self, date=None, columns=None) -> pd.DataFrame:
        """A copy of one day's rows (default: today)."""
        date = self._check(date)
        return self.history(start=date, end=date, columns=columns)

    def close(self, date=None) -> pd.Series:
        """Closing price by permno on `date` (default today): what decisions use.
        The size of DlyPrc, so a no-trade day's bid/ask average counts."""
        day = self.on(date, columns=["dlyprc"])
        return day.set_index("permno")["dlyprc"].abs().rename("close")

    def open(self, date=None) -> pd.Series:
        """Opening price (DlyOpen) by permno on `date` (default today): what
        trades decided yesterday are filled at. Tomorrow's is not visible."""
        day = self.on(date, columns=["dlyopen"])
        return day.set_index("permno")["dlyopen"].rename("open")

    def names(self, date=None) -> pd.DataFrame:
        """Names, tickers and industry codes in force on `date`, by permno."""
        cols = [c for c in NAME_COLS if c in self._data.columns]
        return self.on(date, columns=cols).drop(columns=DATE).set_index("permno")
