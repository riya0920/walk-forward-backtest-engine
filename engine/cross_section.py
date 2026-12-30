"""The two strategies: which stocks to hold, and how much of each.

Everything here is decided at a close, from prices up to and including that
close, and trades at the next open (engine/portfolio.py). The choices are the
ones in docs/CRSP_BACKTEST_PLAN.md; the numbers are in engine/crsp/settings.py.

  Momentum(months)   At each month's last close: hold the 50 stocks that rose
                     most from `months` months ago to one month ago.
  Reversal(days)     At each week's last close: hold the 50 stocks that fell most
                     over the past `days` trading days, and short the 50 that
                     rose most.

Both choose from the list for the month they trade in. That list is built from
the last close of the month before, so it is known by then.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .crsp import settings
from .crsp.market import Market


class Past:
    """What a strategy may look at: the market, through the close of day `i`."""

    def __init__(self, market: Market):
        self._close = market.close.to_numpy(float)
        ret = market.ret.reindex(columns=market.close.columns).to_numpy(float)
        self._growth = np.cumprod(1.0 + np.nan_to_num(ret), axis=0)
        self._col = {t: k for k, t in enumerate(market.close.columns)}
        self._lists = market.lists
        self._deaths = market.deaths
        self.calendar = cal = market.calendar
        self.month = cal.to_period("M")
        week = cal.to_period("W-FRI")
        # the last trading day of a month or week, from the trading calendar
        self._month_end = np.append(self.month[1:] != self.month[:-1], False)
        self._week_end = np.append(week[1:] != week[:-1], False)
        self._ends = {m: i for i, m in enumerate(self.month)}     # month -> its last day

    def is_month_end(self, i: int) -> bool:
        return bool(self._month_end[i])

    def is_week_end(self, i: int) -> bool:
        return bool(self._week_end[i])

    def trade_month(self, i: int) -> pd.Period:
        """The month a decision made at the close of day `i` trades in."""
        return self.month[i] + 1 if self._month_end[i] else self.month[i]

    def listed(self, month: pd.Period) -> list[int]:
        return self._lists.get(month, [])

    def month_end_before(self, i: int, months: int) -> int | None:
        return self._ends.get(self.month[i] - months)

    def rise(self, names: list[int], start: int, end: int, today: int) -> pd.Series:
        """Total return from the close of day `start` to that of `end`, for the
        names with a price on both days and today, and still alive today."""
        assert start <= end <= today
        date = self.calendar[today]
        names = [t for t in names if t in self._col
                 and not (t in self._deaths and self._deaths[t][0] <= date)]
        k = [self._col[t] for t in names]
        out = pd.Series(self._growth[end, k] / self._growth[start, k] - 1.0, index=names)
        priced = np.isfinite(self._close[[start, end, today]][:, k]).all(axis=0)
        return out[priced]


def _best(score: pd.Series, n: int) -> list[int]:
    """The n highest; a tie goes to the lower permno, so a rerun picks the same."""
    return list(score.sort_index().sort_values(ascending=False, kind="stable").index[:n])


@dataclass(frozen=True)
class Momentum:
    months: int
    wait_months: int = 0        # rule 2: how long a held stock may be off the list
    names: int = settings.HOLD_NAMES

    @property
    def label(self) -> str:
        return f"{self.months} months"

    def trades_on(self, past: Past, i: int) -> bool:
        return past.is_month_end(i)

    def target(self, past: Past, i: int, held) -> dict[int, float] | None:
        start = past.month_end_before(i, self.months)
        end = past.month_end_before(i, settings.MOMENTUM_SKIP_MONTHS)
        if start is None or end is None:
            return None
        month = past.trade_month(i)
        waiting = [t for t in held if self._may_wait(past, t, month)]
        score = past.rise(past.listed(month), start, end, i)
        picks = waiting[:self.names] + _best(score, max(self.names - len(waiting), 0))
        return {t: 1.0 / len(picks) for t in picks} if picks else None

    def _may_wait(self, past: Past, name: int, month: pd.Period) -> bool:
        """Off this month's list, but on it at some point in the last `wait_months`."""
        if not self.wait_months or name in past.listed(month):
            return False
        return any(name in past.listed(month - k) for k in range(1, self.wait_months + 1))


@dataclass(frozen=True)
class Reversal:
    days: int
    names: int = settings.HOLD_NAMES
    side: float = settings.REVERSAL_SIDE_WEIGHT

    @property
    def label(self) -> str:
        return f"{self.days} days"

    def trades_on(self, past: Past, i: int) -> bool:
        return past.is_week_end(i)

    def target(self, past: Past, i: int, held) -> dict[int, float] | None:
        if i < self.days:
            return None
        rise = past.rise(past.listed(past.trade_month(i)), i - self.days, i, i)
        if len(rise) < 2 * self.names:
            return None
        fell, rose = _best(-rise, self.names), _best(rise, self.names)
        return ({t: self.side / self.names for t in fell}
                | {t: -self.side / self.names for t in rose})


def momentum_versions(wait_months: int = 0) -> list[Momentum]:
    return [Momentum(m, wait_months) for m in settings.MOMENTUM_MONTHS]


def reversal_versions() -> list[Reversal]:
    return [Reversal(d) for d in settings.REVERSAL_DAYS]
