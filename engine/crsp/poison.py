"""The poison test (task 12): proof that nothing reads the future.

Run the system twice. The second time, every price and return dated on or
after the cutoff is replaced with random garbage. Anything the system produced
BEFORE the cutoff must come out identical in both runs. If it does not, some
step read data from after the moment it was supposed to be living in, and the
test fails and shows the rows that differ.

It is written for any system, not only the data section:

    def run(raw) -> dict[str, Output]:
        ...                                   # anything: data, universe, backtest
        return {"equity": Output(curve, known_at=curve["date"])}

    poison_test(run, raw, cutoff)

Each output says WHEN each of its rows was known (`known_at`), and only rows
known strictly before the cutoff are compared. For the data section:

  gatekeeper_days   what the gatekeeper hands out on every trading day before
                    the cutoff (`on(today)`: prices, flags, names, everything)
                    known at: that day
  universe          the monthly lists; known at: the last day of the month
                    before (when the list is built)

Garbage: prices uniform in [-1000, 1000] (negative ones read as no-trade days),
returns uniform in [-3, 3]. Never NaN, so the poisoned run goes through every
step rather than stopping on a missing value. The seed is fixed so a failure
can be replayed.

Command line, on downloaded years:

    python -m engine.crsp.poison --years 2014 2015
    python -m engine.crsp.poison --years 2014 2015 --peek pipeline   # must FAIL
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
import pandas as pd

from . import settings
from ..data import LookAheadError
from .gatekeeper import Gatekeeper
from .pipeline import RawTables, clean, load_raw
from .universe_picker import build_universe

DATE = "dlycaldt"
PRICE_COLS = ("dlyprc", "dlyopen")
RETURN_COLS = ("dlyret", "dlyretx")
PRICE_RANGE = 1000.0
RETURN_RANGE = 3.0


@dataclass
class Output:
    frame: pd.DataFrame
    known_at: pd.Series         # one timestamp per row of `frame`


class PoisonError(AssertionError):
    """An output known before the cutoff changed when the future was poisoned."""


# ---- the poison ---------------------------------------------------------------

def poison_daily(daily: pd.DataFrame, cutoff, seed: int = 0) -> pd.DataFrame:
    """A copy with every price and return on or after `cutoff` replaced."""
    out = daily.copy()
    after = (out[DATE] >= pd.Timestamp(cutoff)).to_numpy()
    rng = np.random.default_rng(seed)
    n = int(after.sum())
    for col, r in [(c, PRICE_RANGE) for c in PRICE_COLS] + [(c, RETURN_RANGE) for c in RETURN_COLS]:
        if col in out.columns:
            out.loc[after, col] = rng.uniform(-r, r, n)
    return out


def poison_raw(raw: RawTables, cutoff, seed: int = 0) -> RawTables:
    return replace(raw, daily=poison_daily(raw.daily, cutoff, seed))


# ---- the comparison ---------------------------------------------------------

def _before(out: Output, cutoff) -> pd.DataFrame:
    keep = (pd.to_datetime(out.known_at) < pd.Timestamp(cutoff)).to_numpy()
    return out.frame.loc[keep].reset_index(drop=True)


def _fmt(v):
    if isinstance(v, pd.Timestamp):
        return str(v.date()) if v == v.normalize() else str(v)
    return v.item() if hasattr(v, "item") else v


def _same(u, v) -> bool:
    if pd.isna(u) or pd.isna(v):
        return bool(pd.isna(u) and pd.isna(v))
    return bool(u == v)


def _describe_difference(name: str, a: pd.DataFrame, b: pd.DataFrame,
                         show: int = 5) -> str:
    lines = [f"[{name}] clean run: {len(a):,} rows, poisoned run: {len(b):,} rows"]
    if list(a.columns) != list(b.columns):
        lines.append(f"  columns differ: {list(a.columns)} vs {list(b.columns)}")
        return "\n".join(lines)
    if len(a) == len(b):
        diff_cols = [c for c in a.columns
                     if not a[c].astype(object).equals(b[c].astype(object))]
        lines.append(f"  columns that changed: {diff_cols}")
        changed = np.zeros(len(a), dtype=bool)
        for c in diff_cols:
            x, y = a[c].astype(object), b[c].astype(object)
            changed |= ~((x == y).fillna(False).to_numpy(bool) | (x.isna() & y.isna()).to_numpy(bool))
        idx = np.flatnonzero(changed)
        lines.append(f"  rows that changed: {len(idx):,}")
        keys = [c for c in ("month", "permno", DATE) if c in a.columns]
        for i in idx[:show]:
            what = ", ".join(f"{c}: {_fmt(a.at[i, c])!r} -> {_fmt(b.at[i, c])!r}" for c in diff_cols
                             if not _same(a.at[i, c], b.at[i, c]))
            where = " ".join(f"{k}={_fmt(a.at[i, k])}" for k in keys)
            lines.append(f"    {where}  {what}")
    else:
        ra = a.astype(str).agg("|".join, axis=1)
        rb = b.astype(str).agg("|".join, axis=1)
        only_a, only_b = ra[~ra.isin(set(rb))], rb[~rb.isin(set(ra))]
        lines.append(f"  rows only in the clean run: {len(only_a):,}; "
                     f"only in the poisoned run: {len(only_b):,}")
        lines += [f"    clean only:    {r}" for r in only_a.head(show)]
        lines += [f"    poisoned only: {r}" for r in only_b.head(show)]
    return "\n".join(lines)


@dataclass
class PoisonReport:
    cutoff: pd.Timestamp
    rows_compared: dict

    def __str__(self):
        parts = ", ".join(f"{k}: {v:,} rows" for k, v in self.rows_compared.items())
        return f"poison test passed at cutoff {self.cutoff.date()} ({parts} identical)"


def poison_test(run: Callable[[RawTables], dict], raw: RawTables, cutoff=None,
                seed: int = 0) -> PoisonReport:
    """Run `run` on the real tables and on tables poisoned from `cutoff` on;
    raise PoisonError, showing the differences, if any output known before
    the cutoff changed."""
    cutoff = pd.Timestamp(cutoff or settings.POISON_CUTOFF)
    first = run(raw)
    second = run(poison_raw(raw, cutoff, seed))
    problems, sizes = [], {}
    for name in first:
        a, b = _before(first[name], cutoff), _before(second[name], cutoff)
        sizes[name] = len(a)
        if not a.equals(b):
            problems.append(_describe_difference(name, a, b))
    if problems:
        raise PoisonError(f"poisoning data from {cutoff.date()} on changed outputs "
                          f"known before it:\n" + "\n".join(problems))
    return PoisonReport(cutoff, sizes)


# ---- the data section as a system under test ---------------------------------

def data_section_run(cutoff=None, peek: str | None = None) -> Callable[[RawTables], dict]:
    """The gatekeeper and universe picker on cleaned data.

    `peek` plants a deliberate look into the future, to prove the test can
    fail: 'pipeline' adds tomorrow's price to today's row before the data
    reaches the gatekeeper; 'universe' builds each month's list from that
    month's own last day instead of the month before."""
    cutoff = pd.Timestamp(cutoff or settings.POISON_CUTOFF)

    def run(raw: RawTables) -> dict:
        data = clean(raw).data
        if peek == "pipeline":
            data = data.sort_values(["permno", DATE])
            data["tomorrow_price"] = data.groupby("permno")["dlyprc"].shift(-1)
        gk = Gatekeeper(data)
        days = []
        while True:
            if gk.today >= cutoff:
                break
            days.append(gk.on())
            try:
                gk.advance()
            except LookAheadError:          # the last day in the data
                break
        seen = pd.concat(days, ignore_index=True)

        uni = build_universe(data)
        known = uni["month"] - pd.Timedelta(days=1)
        if peek == "universe":
            uni = uni.assign(month=uni["month"] - pd.offsets.MonthBegin(1))
            known = uni["month"] - pd.Timedelta(days=1)
        return {"gatekeeper_days": Output(seen, seen[DATE]),
                "universe": Output(uni, known)}
    return run


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--years", type=int, nargs="+", required=True)
    p.add_argument("--cutoff", default=settings.POISON_CUTOFF)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--peek", choices=["pipeline", "universe"], default=None)
    a = p.parse_args(argv)
    raw = load_raw(a.years)
    try:
        print(poison_test(data_section_run(a.cutoff, a.peek), raw, a.cutoff, a.seed))
        return 0
    except PoisonError as e:
        print("POISON TEST FAILED\n" + str(e))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
