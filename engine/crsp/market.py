"""The cleaned CRSP data in the shape the portfolio engine reads.

`load_market()` reads store.py's cleaned files for every stock that was ever on a
monthly top-500 list (task 11), and lays them out as dates x permnos.

THE FINAL EXAM. Results after LAST_OPEN_YEAR stay unopened until everything is
finished. So no price or return after that year is even read, unless
`final_exam=True`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import settings, tbill
from .loader import DATA_DIR, years_in_window
from .store import load_clean, store_path, stored_calendar

DATE = "dlycaldt"
SPY = 84398                 # permno of the fund that tracks the S&P 500
COLUMNS = ["dlyopen", "dlyprc", "dlyret", "dlyvol", "day_missing", "jump_flag",
           "delisted", "delist_return_used"]


@dataclass
class Market:
    close: pd.DataFrame         # dates x permnos, all of these
    open: pd.DataFrame
    ret: pd.DataFrame           # total return: dividends and splits included
    volume_usd: pd.DataFrame    # average over the past VOLUME_WINDOW_DAYS, today included
    jump: pd.DataFrame          # task 6 flag
    deaths: dict                # permno -> (date, delisting return)
    lists: dict                 # month (Period) -> permnos on that month's list
    cash_rate: pd.Series
    spy: pd.DataFrame           # columns open, close, ret

    @property
    def calendar(self) -> pd.DatetimeIndex:
        return self.close.index

    def until(self, date) -> "Market":
        """Everything known by the close of `date`, for the no-peeking test."""
        cut = lambda f: f.loc[:date]
        month = pd.Timestamp(date).to_period("M")
        return Market(*(cut(f) for f in (self.close, self.open, self.ret, self.volume_usd, self.jump)),
                      deaths={t: d for t, d in self.deaths.items() if d[0] <= pd.Timestamp(date)},
                      lists={m: v for m, v in self.lists.items() if m <= month + 1},
                      cash_rate=cut(self.cash_rate), spy=cut(self.spy))


def build_market(daily: pd.DataFrame, universe: pd.DataFrame, calendar: pd.DatetimeIndex,
                 cash_rate: pd.Series, spy: pd.DataFrame) -> Market:
    """`daily`: cleaned rows, one per permno and day."""
    gone = daily[daily["delisted"]]
    # the delisting day's row carries no price: its return is booked by the engine
    rows = daily[~daily["delisted"]]

    def wide(col, frame=rows):
        return frame.pivot(index=DATE, columns="permno", values=col).reindex(calendar)

    price = rows["dlyprc"].astype(float).abs()
    rows = rows.assign(_close=price.where(price > 0).mask(rows["day_missing"].astype(bool)),
                       _open=rows["dlyopen"].astype(float).where(lambda x: x > 0))
    rows["_usd"] = rows["_close"] * rows["dlyvol"].astype(float)
    close = wide("_close", rows)
    window = settings.VOLUME_WINDOW_DAYS
    # past days only; a stock with no recent price keeps its last known average
    usd = wide("_usd", rows).rolling(window, min_periods=1).mean().ffill()
    months = pd.DatetimeIndex(universe["month"]).to_period("M")
    return Market(
        close=close, open=wide("_open", rows), ret=wide("dlyret").astype(float), volume_usd=usd,
        jump=wide("jump_flag").astype("boolean").fillna(False).astype(bool),
        deaths={int(p): (d, float(r)) for p, d, r in
                zip(gone["permno"], gone[DATE], gone["delist_return_used"])},
        lists={m: [int(p) for p in g] for m, g in universe.groupby(months)["permno"]},
        cash_rate=cash_rate.reindex(calendar), spy=spy.reindex(calendar))


def load_market(final_exam: bool = False, data_dir: Path = DATA_DIR,
                universe: pd.DataFrame | None = None) -> Market:
    """`universe`: other monthly lists to use instead of the saved ones."""
    every = years_in_window()
    store = store_path(every, data_dir)
    years = every if final_exam else [y for y in every if y <= settings.LAST_OPEN_YEAR]
    whole = stored_calendar(store, every)
    calendar = whole[whole.year <= years[-1]]
    if universe is None:
        universe = pd.concat([pd.read_parquet(store / "universe" / f"universe_{y}.parquet")
                              for y in years], ignore_index=True)
    ids = np.union1d(universe["permno"].unique(), [SPY])
    daily = load_clean(store, years, columns=["permno", DATE, *COLUMNS], permnos=ids)
    is_spy = daily["permno"].eq(SPY)
    spy = (daily[is_spy].set_index(DATE)[["dlyopen", "dlyprc", "dlyret"]].astype(float)
           .set_axis(["open", "close", "ret"], axis=1))
    return build_market(daily[~is_spy], universe, calendar,
                        tbill.load(whole, data_dir), spy)
