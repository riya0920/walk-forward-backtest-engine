"""Known patterns in stock returns, to compare the strategies with.

One small table from WRDS (`ff.factors_daily`, Fama and French), one row a day:

    market     all US stocks, above the Treasury bill rate
    small      small companies minus big ones
    cheap      cheap companies (price low against book value) minus expensive ones
    momentum   past winners minus past losers

Only years up to LAST_OPEN_YEAR are downloaded, so 2018-2025 stays unopened.

    python -m engine.crsp.factors          # download once
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from . import settings
from .loader import DATA_DIR, connect

NAMES = {"mktrf": "market", "smb": "small", "hml": "cheap", "umd": "momentum"}

# In plain words: the four patterns' returns for each day in the open years.
SQL = """
    select date, mktrf, smb, hml, umd from ff.factors_daily
    where date between '{start}' and '{end}'
    order by date
"""


def factors_path(data_dir: Path = DATA_DIR) -> Path:
    return Path(data_dir) / "factors" / "factors_daily.parquet"


def download(db=None, data_dir: Path = DATA_DIR) -> Path:
    own = db is None
    db = db or connect()
    try:
        frame = db.raw_sql(SQL.format(start=settings.START_DATE, end=f"{settings.LAST_OPEN_YEAR}-12-31"),
                           date_cols=["date"])
    finally:
        if own:
            db.close()
    path = factors_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def load(days: pd.DatetimeIndex, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """The four patterns on each of `days`. A missing day stops the run."""
    table = pd.read_parquet(factors_path(data_dir))
    table = table.set_index(pd.DatetimeIndex(table["date"]))[list(NAMES)].astype(float)
    out = table.rename(columns=NAMES).reindex(days)
    if out.isna().any().any():
        raise ValueError(f"no known-pattern returns for {out.index[out.isna().any(axis=1)][0].date()}")
    return out


if __name__ == "__main__":
    print("saved", download())
