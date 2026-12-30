"""The data section end to end: raw CRSP tables in, clean daily data out.

    load_raw(years)  -> RawTables  (daily, distributions, delistings, names)
    clean(raw)       -> Cleaned    (data for the gatekeeper + side tables)

Steps, in order: duplicates (task 3), values (4), missing data (5), jump flags
(6), delisting returns (8), names as of date (9). The events table and the
return-rebuild check (task 7) are a check on the data, not a step in it; they
run from `check_events`.

This holds everything in memory, which is fine for a year or two. For the full
history use store.py, which runs the same `clean` on a batch of stocks at a time.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import loader, settings
from .delisting import fill_delisting_returns
from .duplicates import resolve_duplicates
from .events import RebuildResult, build_events, check_return_rebuild
from .jumps import flag_jumps
from .missing import fill_missing
from .names import attach_names
from .values import flag_values


@dataclass
class RawTables:
    daily: pd.DataFrame
    dist: pd.DataFrame
    delist: pd.DataFrame
    names: pd.DataFrame


@dataclass
class Cleaned:
    data: pd.DataFrame          # what the gatekeeper holds
    duplicates: pd.DataFrame    # task 3: rows removed
    review: pd.DataFrame        # task 3: unresolved conflicts
    jump_review: pd.DataFrame   # task 6: human review only (has next-day clues)


def load_raw(years) -> RawTables:
    years = list(years)
    return RawTables(daily=loader.load("daily", years), dist=loader.load("dist", years),
                     delist=loader.load("delist", years), names=loader.load("names", years))


def clean(raw: RawTables, calendar: pd.DatetimeIndex | None = None,
          dropped_default: float = settings.MISSING_DELIST_RETURN_DROPPED,
          merged_default: float = settings.MISSING_DELIST_RETURN_MERGED) -> Cleaned:
    """`calendar` is every trading day; leave it out only when `raw` holds all
    the stocks (cleaning a batch of them is done by store.py)."""
    dup = resolve_duplicates(raw.daily, raw.dist)
    x = fill_missing(flag_values(dup.clean), calendar=calendar)
    jumps = flag_jumps(x, raw.dist)
    x = fill_delisting_returns(jumps.data, raw.delist, dropped_default=dropped_default,
                               merged_default=merged_default)
    x = attach_names(x, raw.names)
    return Cleaned(data=x, duplicates=dup.duplicates, review=dup.review,
                   jump_review=jumps.jump_review)


def check_events(raw: RawTables) -> RebuildResult:
    clean_daily = resolve_duplicates(raw.daily, raw.dist).clean
    return check_return_rebuild(clean_daily, build_events(raw.dist))
