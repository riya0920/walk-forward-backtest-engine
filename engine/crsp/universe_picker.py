"""Monthly universe picker (task 11).

The list for a month is built from the PREVIOUS month's last trading day and
nothing later. The picker reads that day through the gatekeeper (task 10), so
it cannot see past it even by mistake.

On that day a share class is eligible when it is:

  * an ordinary common share, by the five-field rule in codes.py, using the
    share-type fields in force that day (task 9)
  * priced that day: DlyPrc present and not 0, and the day not missing
    (task 5; a no-trade day with a bid/ask price counts as priced)
  * not frozen (task 5), and not the delisting row (task 8)
  * with shares outstanding

Size of a share class = |DlyPrc| x ShrOut. ShrOut is in thousands of shares,
so sizes are in thousands of dollars. A company (permco) with several eligible
share classes is counted ONCE, its size the sum of its classes. Companies are
ranked by that size, largest first (ties: lower permco first), and the top
UNIVERSE_SIZE are kept, each represented by its single largest permno.

Output, one row per company kept:

  month          first day of the month the list is for
  permno         the company's largest eligible share class that day
  permco
  company_size   sum over the company's eligible share classes, $000
  rank           1 = largest
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import codes, settings
from .gatekeeper import Gatekeeper
from .loader import DATA_DIR
from .store import load_clean, stored_calendar

DATE = "dlycaldt"
NEEDED = ["permno", "permco", DATE, "dlyprc", "shrout", "dlydelflg", "day_missing", "frozen",
          *codes.COMMON_SHARE_FIELDS]
OUT_COLS = ["month", "permno", "permco", "company_size", "rank"]


def _eligible(day: pd.DataFrame) -> pd.Series:
    ok = pd.Series(True, index=day.index)
    for col, allowed in codes.COMMON_SHARE_FIELDS.items():
        ok &= day[col].isin(allowed).fillna(False).astype(bool)
    size = day["dlyprc"].astype(float).abs()
    ok &= (size > 0).fillna(False).astype(bool)
    ok &= ~day["day_missing"].astype(bool)
    ok &= ~day["frozen"].astype(bool)
    ok &= ~day["dlydelflg"].eq(codes.DELISTING_ROW_FLAG).fillna(False).astype(bool)
    ok &= (day["shrout"].astype(float) > 0).fillna(False).astype(bool)
    return ok


def pick_month(gk: Gatekeeper, month, size: int = settings.UNIVERSE_SIZE) -> pd.DataFrame:
    """The list for `month`, from the last trading day of the month before.
    The gatekeeper's clock must already be on or after that day."""
    month = pd.Period(month, "M")
    days = gk.calendar_so_far
    prev = days[(days >= month.start_time - pd.offsets.MonthBegin(1))
                & (days < month.start_time)]
    if not len(prev):
        return pd.DataFrame(columns=OUT_COLS)
    day = gk.on(prev[-1])

    day = day[_eligible(day)].assign(
        _size=lambda d: d["dlyprc"].astype(float).abs() * d["shrout"].astype(float))
    if day.empty:
        return pd.DataFrame(columns=OUT_COLS)
    biggest = (day.sort_values(["permco", "_size", "permno"], ascending=[True, False, True])
               .drop_duplicates("permco")[["permco", "permno"]])
    firms = (day.groupby("permco", as_index=False)["_size"].sum()
             .rename(columns={"_size": "company_size"})
             .merge(biggest, on="permco", how="left", validate="one_to_one")
             .sort_values(["company_size", "permco"], ascending=[False, True])
             .head(size))
    firms["rank"] = np.arange(1, len(firms) + 1)
    firms["month"] = month.start_time
    return firms[OUT_COLS].reset_index(drop=True)


def build_universe(data: pd.DataFrame, months=None,
                   size: int = settings.UNIVERSE_SIZE) -> pd.DataFrame:
    """Walk a gatekeeper through the data month by month. `months` defaults to
    every month after the first one in the data."""
    gk = Gatekeeper(data)
    if months is None:
        first, last = gk.today.to_period("M"), pd.Timestamp(data[DATE].max()).to_period("M")
        months = pd.period_range(first + 1, last, freq="M")
    out = []
    for m in (pd.Period(x, "M") for x in months):
        target = m.start_time - pd.Timedelta(days=1)       # last day of the month before
        if target >= gk.today:
            gk.move_to(target)
        out.append(pick_month(gk, m, size))
    frames = [f for f in out if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=OUT_COLS)


def build_universe_from_store(store: Path, years, size: int = settings.UNIVERSE_SIZE,
                              permnos=None) -> pd.DataFrame:
    """The same lists from data cleaned by store.py. Only month-end days are ever
    used, so only those are read, one year (and the December before) at a time.
    `permnos`: choose from these stocks only (run_crsp_survivors.py)."""
    years = sorted(set(years))
    calendar = stored_calendar(store, years)
    month_ends = calendar.to_series().groupby(calendar.to_period("M")).max()
    out = []
    for y in years:
        months = [m for m in month_ends.index if m.year == y and m - 1 in month_ends.index]
        if not months:
            continue
        days = [month_ends[m - 1] for m in months]
        data = load_clean(store, sorted({d.year for d in days}), columns=NEEDED, dates=days, permnos=permnos)
        out.append(build_universe(data, months, size))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=OUT_COLS)


def save_universe(universe: pd.DataFrame, data_dir: Path = DATA_DIR) -> list[Path]:
    """One parquet file per year in `data_dir`/universe/ (git-ignored)."""
    folder = Path(data_dir) / "universe"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for year, part in universe.groupby(universe["month"].dt.year):
        path = folder / f"universe_{year}.parquet"
        part.to_parquet(path, index=False)
        paths.append(path)
    return paths
