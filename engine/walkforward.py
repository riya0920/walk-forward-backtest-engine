"""The walk-forward: choose a version on the past, test it on months not yet seen.

    train 36 months | validate 12 | skip 1 | test 2, then move forward 2

In each window the FINALISTS versions with the highest Sharpe ratio in training
go to validation, and the one that does better there trades the test months.
Only test months count as a result. They join end to end into one account.

Sharpe ratios are after costs, on daily returns above the Treasury bill rate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cross_section import Past
from .crsp import settings
from .crsp.market import SPY, Market
from .portfolio import TRADING_DAYS, ParticipationCost, PortfolioResult, simulate


@dataclass(frozen=True)
class Window:
    train: tuple[pd.Period, pd.Period]          # first and last month, inclusive
    validate: tuple[pd.Period, pd.Period]
    test: tuple[pd.Period, pd.Period]


def windows(last_month, first_month=None) -> list[Window]:
    """Every window whose test months are complete by `last_month`."""
    start, last = pd.Period(first_month or settings.FIRST_TRADE_MONTH, "M"), pd.Period(last_month, "M")
    out = []
    while True:
        a = start + settings.TRAIN_MONTHS
        b = a + settings.VALIDATE_MONTHS
        c = b + settings.SKIP_MONTHS
        d = c + settings.TEST_MONTHS
        if d - 1 > last:
            return out
        out.append(Window((start, a - 1), (a, b - 1), (c, d - 1)))
        start += settings.TEST_MONTHS


def sharpe(returns: pd.Series, cash_rate: pd.Series) -> float:
    extra = returns - cash_rate.reindex(returns.index)
    sd = extra.std()
    return float(extra.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0


def in_months(series: pd.Series, span) -> pd.Series:
    month = series.index.to_period("M")
    return series[(month >= span[0]) & (month <= span[1])]


def trade(market: Market, past: Past, version_for, first_month, last_month=None,
          ignore_jumps: bool = False, on_close=None) -> PortfolioResult:
    """One account of ACCOUNT_USD, opened at the first open of `first_month`.
    `version_for(month)` is the version whose decisions trade in that month.
    `on_close(date, weights)`: see engine/portfolio.py."""
    first = pd.Period(first_month, "M")
    last = past.month[-1] if last_month is None else pd.Period(last_month, "M")
    days = np.flatnonzero((past.month >= first - 1) & (past.month <= last))
    lo, hi = max(int(days[0]), 0), int(days[-1]) + 1
    while lo + 1 < hi and past.month[lo + 1] < first:       # start the evening before
        lo += 1
    started = False

    def decide(i, held):
        nonlocal started
        i += lo
        month = past.trade_month(i)
        if month < first or month > last:
            return None
        version = version_for(month)
        if started and not version.trades_on(past, i):
            return None
        started = True
        return version.target(past, i, held)

    cut = slice(lo, hi)
    return simulate(
        market.close.iloc[cut], market.open.iloc[cut], market.ret.iloc[cut], decide,
        deaths=market.deaths, volume_usd=market.volume_usd.iloc[cut],
        costs=ParticipationCost(portfolio_usd=settings.ACCOUNT_USD, grows_with_account=True),
        cash_rate=market.cash_rate.iloc[cut], borrow_annual=settings.BORROW_ANNUAL,
        postpone_missing=True, give_up_after=settings.MAX_GAP_DAYS,
        ignore_moves=market.jump.iloc[cut] if ignore_jumps else None,
        on_close=None if on_close is None else lambda i, w: on_close(market.calendar[lo + i], w))


@dataclass
class WalkForward:
    choices: pd.DataFrame           # one row per window
    test: PortfolioResult           # the real result: the test months, one account
    test_no_jumps: PortfolioResult  # same trades, flagged jumps count as 0%
    version_returns: dict           # label -> daily returns of that version alone


def walk_forward(market: Market, versions: list, last_month=None,
                 past: Past | None = None, first_test=None) -> WalkForward:
    """`first_test`: leave out the windows that test earlier months. The account
    then starts with ACCOUNT_USD in that month; versions are chosen as before."""
    past = past or Past(market)
    plan = windows(last_month or past.month[-1])
    if first_test is not None:
        plan = [w for w in plan if w.test[0] >= pd.Period(first_test, "M")]
    if not plan:
        raise ValueError("not enough months for one window")
    alone = {v.label: in_months(
        trade(market, past, lambda m, v=v: v, settings.FIRST_TRADE_MONTH, plan[-1].test[1]).returns,
        (pd.Period(settings.FIRST_TRADE_MONTH, "M"), plan[-1].test[1])) for v in versions}
    by_label = {v.label: v for v in versions}

    rows, chosen = [], {}
    for w in plan:
        train = {k: sharpe(in_months(r, w.train), market.cash_rate) for k, r in alone.items()}
        finalists = sorted(train, key=train.get, reverse=True)[:settings.FINALISTS]
        valid = {k: sharpe(in_months(alone[k], w.validate), market.cash_rate) for k in finalists}
        best = max(finalists, key=valid.get)
        for m in pd.period_range(*w.test, freq="M"):
            chosen[m] = by_label[best]
        rows.append({"test_from": str(w.test[0]), "test_to": str(w.test[1]), "chosen": best,
                     "finalists": ", ".join(finalists), "train_sharpe": train[best],
                     "validate_sharpe": valid[best],
                     "test_sharpe_alone": sharpe(in_months(alone[best], w.test), market.cash_rate)})
    span = (plan[0].test[0], plan[-1].test[1])
    runs = [trade(market, past, chosen.__getitem__, *span, ignore_jumps=j) for j in (False, True)]
    for r in runs:
        r.returns, r.equity = in_months(r.returns, span), in_months(r.equity, span)
    return WalkForward(pd.DataFrame(rows), runs[0], runs[1], alone)


def buy_and_hold_spy(market: Market, first_month, last_month) -> PortfolioResult:
    """$10 million put into SPY at the same first open, dividends included."""
    span = (pd.Period(first_month, "M"), pd.Period(last_month, "M"))
    month = market.calendar.to_period("M")
    lo = int(np.flatnonzero(month >= span[0])[0]) - 1
    hi = int(np.flatnonzero(month <= span[1])[-1]) + 1
    one = lambda c: market.spy[[c]].iloc[lo:hi].set_axis([SPY], axis=1)
    r = simulate(one("close"), one("open"), one("ret"),
                 lambda i, held: {SPY: 1.0} if i == 0 else None,
                 costs=ParticipationCost(fixed_bps=3.0, impact_bps_at_full_participation=0.0))
    r.returns, r.equity = in_months(r.returns, span), in_months(r.equity, span)
    return r
