"""Clean many years without holding them in memory.

A cleaned year takes over 2 GB in memory, so 2000-2025 cannot be cleaned in
one go. Every cleaning step (tasks 3-9) works on one stock at a time, so the
stocks are split into batches by permno: each batch is read across ALL the
years, cleaned, written to disk and dropped before the next one starts. A
stock is never split between batches, and never split at a year end, so its
history (past 60 returns, gap length, last price) is complete.

The only thing the steps share across stocks is the trading calendar. It is
collected from every stock first and handed to each batch, so a day on which
one batch happens to have no rows is still a trading day for it.

Batches change how much is in memory, not the result: cleaning in batches
gives the same rows as cleaning everything at once (tests/test_crsp_store.py).

On disk (git-ignored), one folder per range of years:

    data/crsp/clean/2000_2025/2015/part_003.parquet
    data/crsp/clean/2000_2025/store.json      written last: the store is complete

`load_clean` refuses a store that is incomplete, or that was cleaned with
other values in settings.py than the current ones.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import loader, settings
from .loader import DATA_DIR
from .pipeline import Cleaned, RawTables, clean

DATE = "dlycaldt"
# Raw daily rows per batch. Only trades memory for speed: any value gives the
# same result. Measured peak memory: 2.0 GB at 500,000 and 3.1 GB at 1,000,000.
BATCH_ROWS = 500_000


class StoreError(RuntimeError):
    """The cleaned files are missing, incomplete or out of date."""


def store_path(years, data_dir: Path = DATA_DIR) -> Path:
    return Path(data_dir) / "clean" / "{}_{}".format(min(years), max(years))


def _settings_used() -> dict:
    return {k: getattr(settings, k) for k in (
        "DUPLICATE_PRICE_TOLERANCE", "MAX_GAP_DAYS", "JUMP_MULTIPLE", "JUMP_WINDOW_DAYS",
        "JUMP_MIN_MOVE", "NEW_STOCK_JUMP", "MISSING_DELIST_RETURN_DROPPED",
        "MISSING_DELIST_RETURN_MERGED")}


def _check_years(years, data_dir: Path) -> list[int]:
    years = sorted(set(years))
    if years != list(range(years[0], years[-1] + 1)):
        raise ValueError(f"years must follow each other, got {years}: a skipped year would "
                         f"join a stock's last day before it to its first day after it")
    absent = [str(loader.chunk_path(t, y, data_dir)) for t in loader.TABLES for y in years
              if not loader.chunk_path(t, y, data_dir).exists()]
    if absent:
        raise FileNotFoundError(f"{len(absent)} file(s) not downloaded, first: {absent[0]}")
    return years


def scan(years, data_dir: Path = DATA_DIR) -> tuple[pd.DatetimeIndex, pd.Series]:
    """The trading calendar and the number of daily rows per permno, reading
    only those two columns, one year at a time."""
    days, rows = [], []
    for y in years:
        k = pd.read_parquet(loader.chunk_path("daily", y, data_dir), columns=["permno", DATE])
        days.append(k[DATE].drop_duplicates())
        rows.append(k["permno"].value_counts())
    calendar = pd.DatetimeIndex(np.sort(pd.concat(days).unique()))
    return calendar, pd.concat(rows).groupby(level=0).sum().sort_index()


def permno_batches(rows_per_permno: pd.Series, batch_rows: int = BATCH_ROWS) -> list[tuple[int, int]]:
    """(first, last) permno of each batch: whole stocks, about `batch_rows` each."""
    before = rows_per_permno.cumsum() - rows_per_permno
    group = (before // batch_rows).to_numpy()
    permnos = pd.Series(rows_per_permno.index.to_numpy())
    return [(int(p.iloc[0]), int(p.iloc[-1])) for _, p in permnos.groupby(group)]


def load_batch(years, first: int, last: int, data_dir: Path = DATA_DIR) -> RawTables:
    """All four raw tables for permnos first..last, across every year."""
    def read(table):
        parts = [pd.read_parquet(loader.chunk_path(table, y, data_dir),
                                 filters=[("permno", ">=", first), ("permno", "<=", last)])
                 for y in years]
        full = [p for p in parts if len(p)] or parts[:1]
        frame = pd.concat(full, ignore_index=True)
        # a name in force over a year end is in both years' files (see loader.load)
        return frame.drop_duplicates(ignore_index=True) if table == "names" else frame
    return RawTables(**{t: read(t) for t in ("daily", "dist", "delist", "names")})


def _fixed_types(data: pd.DataFrame, raw_daily: pd.DataFrame) -> pd.DataFrame:
    """The same column types in every file. A batch where a day had to be added
    has empty cells in whole-number columns, which pandas turns into decimals."""
    types = {c: "Int64" for c in raw_daily.columns
             if c != "permno" and pd.api.types.is_integer_dtype(raw_daily[c].dtype)}
    types |= {"siccd": "Int64", "delist_type": "string"}
    return data.astype({c: t for c, t in types.items() if c in data.columns})


def build_store(years, data_dir: Path = DATA_DIR, batch_rows: int = BATCH_ROWS,
                on_batch: Callable[[RawTables, Cleaned], None] | None = None,
                say: Callable[[str], None] = lambda text: None) -> Path:
    """Clean `years` batch by batch into the store. `on_batch(raw, cleaned)` sees
    each batch before it is dropped (the quality report counts there).

    Everything is written to a temporary folder that replaces the old store
    only at the end, so an interrupted run never leaves half a store behind."""
    years = _check_years(years, data_dir)
    calendar, rows = scan(years, data_dir)
    batches = permno_batches(rows, batch_rows)
    final = store_path(years, data_dir)
    tmp = final.with_name(final.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    for y in years:
        (tmp / str(y)).mkdir(parents=True)

    written = 0
    for i, (first, last) in enumerate(batches):
        raw = load_batch(years, first, last, data_dir)
        cleaned = clean(raw, calendar=calendar)
        cleaned.data = _fixed_types(cleaned.data, raw.daily)
        for y, part in cleaned.data.groupby(cleaned.data[DATE].dt.year):
            part.to_parquet(tmp / str(y) / f"part_{i:03d}.parquet", index=False)
        written += len(cleaned.data)
        if on_batch:
            on_batch(raw, cleaned)
        say(f"batch {i + 1} of {len(batches)}: {len(cleaned.data):,} rows")
        del raw, cleaned

    (tmp / "store.json").write_text(json.dumps({
        "years": years, "rows": written, "batches": len(batches),
        "settings": _settings_used()}, indent=1), encoding="utf-8")
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)
    return final


def load_clean(store: Path, years, columns=None, dates=None, permnos=None) -> pd.DataFrame:
    """Cleaned rows for `years`, sorted by permno and date. Ask only for the
    columns, dates and stocks needed: a whole year with every column is over 2 GB."""
    store = Path(store)
    if not (store / "store.json").exists():
        raise StoreError(f"no complete cleaned data in {store}: run build_store first")
    meta = json.loads((store / "store.json").read_text(encoding="utf-8"))
    if meta["settings"] != _settings_used():
        changed = [k for k, v in _settings_used().items() if meta["settings"].get(k) != v]
        raise StoreError(f"{store} was cleaned with other settings ({', '.join(changed)}): "
                         f"run build_store again")
    outside = sorted(set(years) - set(meta["years"]))
    if outside:
        raise StoreError(f"{store} does not cover {outside}")
    filters = ([] if dates is None else [(DATE, "in", list(pd.DatetimeIndex(dates)))])
    filters += [] if permnos is None else [("permno", "in", [int(p) for p in permnos])]
    parts = [pd.read_parquet(f, columns=columns, filters=filters or None)
             for y in sorted(set(years)) for f in sorted((store / str(y)).glob("part_*.parquet"))]
    full = [p for p in parts if len(p)] or parts[:1]
    return pd.concat(full, ignore_index=True).sort_values(["permno", DATE], ignore_index=True)


def stored_calendar(store: Path, years) -> pd.DatetimeIndex:
    """Trading days in the store, without loading any prices."""
    days = [pq.read_table(f, columns=[DATE]).column(0).unique().to_pandas()
            for y in years for f in (Path(store) / str(y)).glob("part_*.parquet")]
    return pd.DatetimeIndex(np.sort(pd.concat(days).unique()))
