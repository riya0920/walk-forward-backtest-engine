"""The daily Treasury bill rate: what unused cash earns.

One small table from WRDS (`ff.factors_monthly`, column `rf`): the one-month
Treasury bill return, as a fraction. Each month's return is spread evenly over
its trading days, so that the days compound back to it.

Not `ff.factors_daily`: WRDS rounds that one to 4 decimals, which is as large as
the rate itself. It gives 0% for 2003 and 5.1% for 2025; the monthly table gives
1.0% and 4.2%.

Same rules as loader.py: the saved WRDS login only, a file under `data/crsp/`
that git ignores, written whole or not at all.

Download:   python -m engine.crsp.tbill
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from . import settings
from .loader import DATA_DIR, connect

# In plain words: the one-month Treasury bill return for each month in the window.
SQL = """
    select date, rf from ff.factors_monthly
    where date between '{start}' and '{end}'
    order by date
"""


def tbill_path(data_dir: Path = DATA_DIR) -> Path:
    return Path(data_dir) / "tbill" / "tbill_monthly.parquet"


def download(db=None, data_dir: Path = DATA_DIR, end: str = settings.END_DATE) -> Path:
    own = db is None
    db = db or connect()
    try:
        frame = db.raw_sql(SQL.format(start=settings.START_DATE, end=end),
                           date_cols=["date"])
    finally:
        if own:
            db.close()
    path = tbill_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def load(calendar: pd.DatetimeIndex, data_dir: Path = DATA_DIR) -> pd.Series:
    """The rate for each trading day. Pass the WHOLE trading calendar, not a few
    days of it: a month's return is divided by the days found in that month.

    A month without a rate stops the run: no gap is filled, because no rule was
    agreed for it."""
    table = pd.read_parquet(tbill_path(data_dir))
    monthly = table["rf"].astype(float).set_axis(pd.DatetimeIndex(table["date"]).to_period("M"))
    month = pd.Series(pd.DatetimeIndex(calendar).to_period("M"), index=calendar)
    rate = month.map(monthly)
    if rate.isna().any():
        raise ValueError(f"no Treasury bill rate for {month[rate.isna()].iloc[0]}")
    days = month.map(month.value_counts())
    return ((1.0 + rate) ** (1.0 / days) - 1.0).rename("tbill")


if __name__ == "__main__":
    print("saved", download())
