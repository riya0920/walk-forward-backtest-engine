"""Cross-sectional portfolio backtest over a universe with delistings.

Differences from the single-instrument loop in backtest.py, each of which is a
place a naive multi-asset backtest goes wrong:

  * Membership is point-in-time. On each rebalance the strategy ranks only the
    names LISTED on that date. It cannot buy a name that has not listed yet, and
    it cannot avoid one that is about to die.
  * Delisting is a cash event, not a missing row. When a held name delists, the
    position is closed at the delisting return -- -100% for a bankruptcy. The
    common bug is to drop the row, which silently converts a total loss into "no
    position", and that single line is most of survivorship bias. The freed
    weight is cash (earning nothing) until the next rebalance, and the dead name
    cannot be bought again on its delisting day. With CRSP data the return is
    `delist_return_used` from engine/crsp/delisting.py.
  * Costs are charged on turnover, including the forced liquidation at delisting.
  * Shorts pay a borrowing fee, and pay the dividends of what they borrowed.
  * Participation-based slippage: the cost of trading scales with how much of a
    day's volume you are. A strategy that looks fine at $1m and dies at $100m is
    the normal case, and a fixed-bps model cannot show it.

HOW A DAY IS COUNTED. Decide at a close, trade at the next open. On a trade day:

    the OLD holdings carry the overnight move (previous close -> open)
    costs are paid at the open
    the NEW holdings carry the rest of the day (open -> close)

On every other day a holding earns its full close-to-close return, and holdings
drift: they are not reset to equal size until the next rebalance. Each day's
result is dated the day it was earned.

An earlier version counted only open -> close, every day. On the synthetic
universe that was nearly invisible. On real stocks it threw away most of the
return: $1 spread equally over the 500 largest US companies, 2000-2025, came to
$1.52 instead of $10.22. backtest.py had the same bug, fixed there first.

WHAT THE UNIVERSE PROVIDES. `universe.prices` has "close" and "open" frames
(dates x names) and may also have:

    "ret"         total return, dividends and splits included. Then holdings earn
                  it and names are ranked on it. Without it, returns come from
                  "close", which is right only for prices with no splits or
                  dividends in them.
    "volume_usd"  usual daily dollar volume, from PAST days only. Then each
                  trade's cost uses its own name's volume on the decision day.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .universe import Universe

TRADING_DAYS = 252


@dataclass
class ParticipationCost:
    """Cost model with a size-dependent term.

    total_bps = fixed + impact_coefficient * sqrt(participation)

    The square-root form is the standard market-impact shape (Almgren et al.).
    `participation` is order size over daily volume. At 1% participation the
    impact term is a tenth of its value at 100%, which is why capacity analysis
    has to be non-linear -- doubling AUM does not double costs, it does worse
    than that per dollar as you climb.
    """
    fixed_bps: float = 3.0
    impact_bps_at_full_participation: float = 120.0
    daily_volume_usd: float = 5_000_000.0
    portfolio_usd: float = 1_000_000.0
    grows_with_account: bool = False    # True: price trades on what the account is worth now

    def cost_bps(self, weight_traded: float, volume_usd: float | None = None,
                 account: float = 1.0) -> float:
        """`volume_usd` is the name's own daily volume; `daily_volume_usd` if None.
        `account` is the account's value as a multiple of `portfolio_usd`."""
        if weight_traded <= 0:
            return 0.0
        volume = self.daily_volume_usd if volume_usd is None else volume_usd
        size = self.portfolio_usd * (account if self.grows_with_account else 1.0)
        notional = abs(weight_traded) * size
        participation = min(notional / max(volume, 1.0), 1.0)
        return self.fixed_bps + self.impact_bps_at_full_participation * np.sqrt(participation)


@dataclass
class PortfolioResult:
    equity: pd.Series
    returns: pd.Series
    turnover: float
    costs_paid: float
    delist_hits: int
    delist_pnl: float
    n_rebalances: int
    borrow_paid: float = 0.0
    interest_earned: float = 0.0
    postponed: int = 0                  # trades moved to a later day for want of a price
    daily_costs: pd.Series | None = None    # trading costs of each day, share of the account
    given_up: int = 0                   # holdings closed because the price stopped
    meta: dict = field(default_factory=dict)

    def sharpe(self) -> float:
        r = self.returns.dropna()
        if len(r) < 2 or r.std() == 0:
            return 0.0
        return float(r.mean() / r.std() * np.sqrt(TRADING_DAYS))

    def max_drawdown(self) -> float:
        eq = self.equity
        return float((eq / eq.cummax() - 1).min())

    def total_return(self) -> float:
        return float(self.equity.iloc[-1] / self.equity.iloc[0] - 1)

    def summary(self) -> dict:
        return {"sharpe": self.sharpe(), "max_drawdown": self.max_drawdown(),
                "total_return": self.total_return(), "turnover": self.turnover,
                "costs_paid": self.costs_paid, "delist_hits": self.delist_hits,
                "delist_pnl": self.delist_pnl, **self.meta}


def run_portfolio(universe: Universe, rank_fn, *, top_n: int = 10,
                  rebalance_every: int = 20, lookback: int = 60,
                  costs: ParticipationCost | None = None,
                  restrict_to: list[str] | None = None) -> PortfolioResult:
    """`rank_fn(history_df) -> pd.Series` of scores; highest scores are bought.

    `restrict_to` is how the survivorship experiment is run: pass the survivor
    list to reproduce the contaminated backtest, or None for the honest one.
    """
    idx = universe.index
    frames = set(universe.prices.columns.get_level_values(0))
    close = universe.prices["close"]
    if "ret" in frames:
        ret = universe.prices["ret"]
    else:       # against the last known close, so a gap's move is not lost
        ret = close / close.ffill().shift(1) - 1.0
    volume = universe.prices["volume_usd"] if "volume_usd" in frames else None
    allowed = None if restrict_to is None else set(restrict_to)

    def decide(i, held):
        if i < lookback or (i - lookback) % rebalance_every:
            return None
        # A name delisting today has just been settled to cash; it is still a
        # member today (its last day), but it can no longer be bought: there is
        # nothing left to hold tomorrow.
        date = idx[i]
        eligible = [t for t in universe.members_on(date)
                    if universe.delist_event(t, date)[0] is None
                    and (allowed is None or t in allowed)]
        if len(eligible) < 2:
            return None
        hist = close.iloc[i - lookback:i + 1][eligible]
        if "ret" in frames:
            hist = _growth(ret.iloc[i - lookback:i + 1][eligible], hist)
        picks = list(rank_fn(hist).dropna().sort_values(ascending=False).index[:top_n])
        return {t: 1.0 / len(picks) for t in picks}

    deaths = {t: (l.end, l.delist_return) for t, l in universe.listings.items()
              if l.end is not None and l.delist_reason is not None}
    return simulate(close, universe.prices["open"], ret, decide, deaths=deaths,
                    costs=costs, volume_usd=volume)


def simulate(close: pd.DataFrame, open_: pd.DataFrame, ret: pd.DataFrame, decide, *,
             deaths: dict | None = None, costs: ParticipationCost | None = None,
             volume_usd: pd.DataFrame | None = None, cash_rate: pd.Series | None = None,
             borrow_annual: float = 0.0, postpone_missing: bool = False,
             give_up_after: int | None = None,
             ignore_moves: pd.DataFrame | None = None, on_close=None) -> PortfolioResult:
    """The day-by-day account. All frames are dates x names.

    `decide(i, held) -> {name: weight} or None`, called at the close of day i with
    the names held. None means no trade. A negative weight is a short; whatever
    the weights leave over is cash. It must use nothing dated after day i.

    `deaths`            {name: (date, return)}: settled to cash that day.
    `cash_rate`         what cash earns, per trading day. Cash includes the money
                        received from short sales.
    `borrow_annual`     fee on the value shorted, a year.
    `postpone_missing`  a name with no price on its trade day is tried again at
                        each following open, until it trades or a newer decision
                        replaces it; the other trades go ahead. False stops the run.
    `give_up_after`     a holding with no price for more than this many trading days
                        in a row is closed at its last known price, for the usual
                        trading cost. The same count as `frozen` in
                        engine/crsp/missing.py. None: it is held until it trades.
    `ignore_moves`      True where a name's move that day counts as 0%.
    `on_close(i, w)`    only watches: told each close what share of the account each
                        name will be the next day, waiting trades included.
    """
    costs = costs or ParticipationCost()
    idx, names = close.index, list(close.columns)
    col = {t: k for k, t in enumerate(names)}
    close_ = close.to_numpy(float)
    open_a = open_.reindex(columns=names).to_numpy(float)
    ret_ = ret.reindex(columns=names).to_numpy(float)
    vol_ = None if volume_usd is None else volume_usd.reindex(columns=names).to_numpy(float)
    rate = np.zeros(len(idx)) if cash_rate is None else cash_rate.reindex(idx).to_numpy(float, copy=True)
    if np.isnan(rate[1:]).any():
        raise ValueError("the cash rate is missing on some trading days")
    rate[0] = 0.0                       # the account opens at the first close
    skip = None if ignore_moves is None else ignore_moves.reindex(columns=names).to_numpy(bool)
    died_on: dict = {}
    for t, (date, r) in (deaths or {}).items():
        died_on.setdefault(date, {})[t] = r

    # what each price move is worth, worked out once for every name and day
    tradable = np.isfinite(open_a) & (open_a > 0) & np.isfinite(close_)
    whole_day = 1.0 + np.where(np.isfinite(ret_), ret_, 0.0)     # no price: the value stands
    with np.errstate(divide="ignore", invalid="ignore"):
        intraday = np.where(tradable, close_ / open_a, 1.0)
        overnight = whole_day / intraday
    if skip is not None:
        whole_day, intraday, overnight = (np.where(skip, 1.0, m)
                                          for m in (whole_day, intraday, overnight))

    held: dict = {}                     # value of each holding; the account starts at 1
    cash = equity = 1.0
    pending: dict | None = None         # target weights still waiting to trade
    retrying = False                    # today only finishes an earlier trade day
    eq_curve, ret_curve, cost_curve = [], [], []
    turnover = costs_total = delist_pnl = borrow_total = interest_total = 0.0
    delist_hits = n_rebalances = postponed = given_up = 0
    no_price = np.zeros(len(names), dtype=int)      # days in a row without one, so far

    def bps(ticker, weight, decided_at, account) -> float:
        if vol_ is None:
            return costs.cost_bps(weight, account=account)
        v = vol_[decided_at, col[ticker]]
        if not np.isfinite(v):
            raise ValueError(f"{ticker} has no past volume on {idx[decided_at].date()}, "
                             f"so its trading cost is unknown")
        return costs.cost_bps(weight, v, account)

    def settle(ticker, i, death_return, account) -> None:
        """A dead holding becomes cash at its delisting return."""
        nonlocal cash, turnover, costs_total, delist_pnl, delist_hits
        value = held.pop(ticker)
        weight = value / account
        cost = abs(weight) * bps(ticker, abs(weight), i - 1, account) / 10_000
        cash += value * (1.0 + death_return) - cost * account
        delist_pnl += weight * death_return
        delist_hits += 1
        turnover += abs(weight)
        costs_total += cost

    for i, date in enumerate(idx):
        before, costs_before = equity, costs_total
        deaths_today = died_on.get(date, {})

        # ---- the night: interest on cash, the fee on shorts ------------------
        interest = cash * rate[i]
        shorted = -sum(v for v in held.values() if v < 0)
        fee = shorted * borrow_annual / TRADING_DAYS
        cash += interest - fee
        interest_total += interest / before if before else 0.0
        borrow_total += fee / before if before else 0.0

        # ---- a name with no price today died before the open -----------------
        for t, r in deaths_today.items():
            if not tradable[i, col[t]]:
                if t in held:
                    settle(t, i, r, before)
                if pending is not None:
                    pending.pop(t, None)        # nothing left to buy: that part is cash

        if pending is None:
            for t in held:
                held[t] *= whole_day[i, col[t]]
        else:
            # ---- trade at the open ------------------------------------------
            ready = [t for t in pending if tradable[i, col[t]]]
            late = [t for t in pending if not tradable[i, col[t]]]
            if late and not postpone_missing:
                raise ValueError(f"{late[0]} must trade on {date.date()} but has no opening or "
                                 f"closing price, and no rule has been agreed for that")
            for t in held:                      # the old holdings carry the night
                k = col[t]
                held[t] *= overnight[i, k] if tradable[i, k] else whole_day[i, k]
            at_open = cash + sum(held.values())
            cost = 0.0
            for t in ready:
                now, want = held.get(t, 0.0), pending[t] * at_open
                delta = abs(want - now) / at_open
                if delta:
                    turnover += delta
                    cost += delta * bps(t, delta, i - 1, at_open) / 10_000
            costs_total += cost
            shrink = 1.0 - cost                 # costs come off every new holding alike
            for t in ready:
                now, want = held.get(t, 0.0), pending[t] * at_open * shrink
                cash -= want - now
                held[t] = want
            cash -= cost * at_open
            for t in held:                      # the new holdings carry the day
                k = col[t]
                if tradable[i, k]:
                    held[t] *= intraday[i, k]
            for t in [t for t in ready if pending[t] == 0.0]:
                del held[t]
            n_rebalances += 0 if retrying else 1
            postponed += 0 if retrying else len(late)      # not once more for each retry
            retrying = bool(late)
            pending = {t: pending[t] for t in late} or None

        # ---- a name that traded today and died settles at the close ----------
        for t, r in deaths_today.items():
            if t in held:
                settle(t, i, r, cash + sum(held.values()))

        # ---- a name whose price has stopped is closed at its last value -------
        no_price = np.where(np.isfinite(close_[i]), 0, no_price + 1)
        if give_up_after is not None:
            for t in [t for t in held if no_price[col[t]] > give_up_after]:
                account = cash + sum(held.values())
                value = held.pop(t)
                weight = abs(value) / account
                cost = weight * bps(t, weight, i, account) / 10_000
                cash += value - cost * account
                turnover += weight
                costs_total += cost
                given_up += 1
                if pending is not None:
                    pending.pop(t, None)

        equity = cash + sum(held.values())
        eq_curve.append(equity)
        ret_curve.append(equity / before - 1.0 if before else 0.0)
        cost_curve.append(costs_total - costs_before)

        # ---- decide at the close; it trades at the next open -----------------
        if i + 1 < len(idx):
            target = decide(i, tuple(held))
            if target is not None:              # a newer decision replaces a waiting one
                pending = {t: 0.0 for t in held} | {t: float(w) for t, w in target.items()}
                retrying = False

        # ---- show what the account goes into the next day with ---------------
        if on_close is not None:
            weights = {t: v / equity for t, v in held.items()} if equity else {}
            weights |= pending or {}            # trades waiting for the next open
            on_close(i, {t: w for t, w in weights.items() if w})

    return PortfolioResult(
        equity=pd.Series(eq_curve, index=idx), returns=pd.Series(ret_curve, index=idx),
        turnover=turnover, costs_paid=costs_total, delist_hits=delist_hits,
        delist_pnl=delist_pnl, n_rebalances=n_rebalances, borrow_paid=borrow_total,
        interest_earned=interest_total, postponed=postponed, given_up=given_up,
        daily_costs=pd.Series(cost_curve, index=idx))


def _growth(ret: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """What 1 unit held from the first day of the window grew to, dividends and
    splits included. Empty where the name has no price that day."""
    r = ret.fillna(0.0)
    r.iloc[0] = 0.0
    return (1.0 + r).cumprod().where(close.notna())


def momentum_rank(hist: pd.DataFrame) -> pd.Series:
    """Total return over the lookback. Test cargo, not an alpha claim."""
    return hist.iloc[-1] / hist.iloc[0] - 1.0


def reversal_rank(hist: pd.DataFrame) -> pd.Series:
    return -(hist.iloc[-1] / hist.iloc[0] - 1.0)
