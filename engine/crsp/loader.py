"""Download CRSP daily stock data (CIZ format) from WRDS, one year per file.

Login: `wrds.Connection()` with its saved login only. The username comes from
the PGUSER environment variable and the password from the pgpass file WRDS
created; neither is ever written in this repo.

Licensed data: everything lands under `data/crsp/`, which `.gitignore` keeps
out of git. Never commit those files.

Resuming: each (table, year) is written to a temporary file and renamed only
once complete, and a year whose file already exists is skipped. A dropped
connection costs at most the one year that was in flight.

Column names are CRSP's CIZ names, unchanged. What each replaces from the
legacy (SIZ) file:

  daily  (crsp.dsf_v2)            dlycaldt=date, dlyprc=prc, dlyopen=openprc,
                                  dlyret=ret, dlyretx=retx, dlyvol=vol,
                                  dlycumfacpr=cfacpr, dlycumfacshr=cfacshr;
                                  plus dlyprcflg (no-trade / missing flags),
                                  dlydelflg (the delisting row), dlyretmissflg
  names  (crsp.stksecurityinfohist) secinfostartdt=namedt, secinfoenddt=nameendt,
                                  issuernm=comnam; shrcd -> five fields
                                  (sharetype, securitytype, securitysubtype,
                                  usincflg, issuertype); exchcd -> primaryexch
                                  + conditionaltype
  delist (crsp.stkdelists)        delistingdt=dlstdt, delret=dlret;
                                  dlstcd -> delactiontype, delstatustype,
                                  delreasontype, delpaymenttype
  dist   (crsp.stkdistributions)  disexdt=exdt, disdivamt=divamt, disfacpr=facpr;
                                  distcd -> distype, disdetailtype, ...

Run one year:   python -m engine.crsp.loader --year 2025
Run all years:  python -m engine.crsp.loader --all
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import settings

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "crsp"


@dataclass(frozen=True)
class Table:
    name: str
    sql: str                 # takes {start} and {end}, both 'YYYY-MM-DD'
    date_cols: tuple[str, ...]
    int_cols: tuple[str, ...] = ("permno",)


# Daily stock file. In plain words: every security's daily row (price, open,
# returns with and without dividends, volume, shares outstanding, the
# cumulative split factors, and the flags saying whether the price is a real
# trade and whether the row is the delisting row) for each trading date in the
# year. All securities are kept here; choosing common shares happens later,
# from the names file, as of each date.
DAILY = Table(
    name="daily",
    sql="""
        select permno, permco, dlycaldt,
               dlyprc, dlyprcflg, dlyopen,
               dlyret, dlyretx, dlyretmissflg,
               dlyvol, shrout, dlycumfacpr, dlycumfacshr,
               dlydelflg
        from crsp.dsf_v2
        where dlycaldt between '{start}' and '{end}'
        order by permno, dlycaldt
    """,
    date_cols=("dlycaldt",),
    int_cols=("permno", "permco"),
)

# Names file. In plain words: every stretch of time during which a security's
# descriptive details (ticker, company name, share-type fields, exchange,
# industry code) stayed the same, for every stretch that was in force at any
# point during the year. A stretch that spans several years appears in each of
# those years' files; `load()` keeps one copy.
NAMES = Table(
    name="names",
    sql="""
        select permno, permco, secinfostartdt, secinfoenddt,
               ticker, issuernm, securitynm,
               sharetype, securitytype, securitysubtype, usincflg, issuertype,
               primaryexch, conditionaltype, siccd
        from crsp.stksecurityinfohist
        where secinfostartdt <= '{end}' and secinfoenddt >= '{start}'
        order by permno, secinfostartdt
    """,
    date_cols=("secinfostartdt", "secinfoenddt"),
    int_cols=("permno", "permco"),
)

# Delisting file. In plain words: every security that stopped trading during
# the year: the date, why and how it left (the four codes that replaced the
# old delisting code), the delisting return and, if that return is missing,
# CRSP's reason, plus the date of the extra daily row that carries the return.
DELIST = Table(
    name="delist",
    sql="""
        select permno, delistingdt, deldlydt,
               delactiontype, delstatustype, delreasontype, delpaymenttype,
               delret, delretmisstype
        from crsp.stkdelists
        where delistingdt between '{start}' and '{end}'
        order by permno, delistingdt
    """,
    date_cols=("delistingdt", "deldlydt"),
)

# Distributions file. In plain words: every dividend, split, stock dividend
# and other payout whose ex-date falls in the year: what kind it was (the
# fields that replaced the old distribution code), the cash amount per share,
# and the factors that adjust price and share counts for splits.
DIST = Table(
    name="dist",
    sql="""
        select permno, disexdt, disseqnbr,
               distype, disdetailtype, disfreqtype, dispaymenttype, disordinaryflg,
               disdivamt, disfacpr, disfacshr
        from crsp.stkdistributions
        where disexdt between '{start}' and '{end}'
        order by permno, disexdt, disseqnbr
    """,
    date_cols=("disexdt",),
)

TABLES = {t.name: t for t in (DAILY, NAMES, DELIST, DIST)}


def years_in_window(start: str = settings.START_DATE,
                    end: str = settings.END_DATE) -> list[int]:
    return list(range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1))


def year_bounds(year: int, start: str = settings.START_DATE,
                end: str = settings.END_DATE) -> tuple[str, str]:
    """The part of `year` inside the sample window, as 'YYYY-MM-DD' strings."""
    lo = max(pd.Timestamp(year, 1, 1), pd.Timestamp(start))
    hi = min(pd.Timestamp(year, 12, 31), pd.Timestamp(end))
    if lo > hi:
        raise ValueError("{} is outside {}..{}".format(year, start, end))
    return lo.strftime("%Y-%m-%d"), hi.strftime("%Y-%m-%d")


def chunk_path(table: str, year: int, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / table / "{}_{}.parquet".format(table, year)


def connect():
    """WRDS connection from the saved login. Imported here, not at module top,
    so tests and CI never need the `wrds` package."""
    import wrds
    return wrds.Connection()


def download_year(db, table: Table, year: int, data_dir: Path = DATA_DIR,
                  force: bool = False) -> tuple[Path, int | None]:
    """Fetch one (table, year) to parquet. Returns (path, rows), with rows None
    when the file already existed and was skipped."""
    path = chunk_path(table.name, year, data_dir)
    if path.exists() and not force:
        return path, None
    start, end = year_bounds(year)
    frame = db.raw_sql(table.sql.format(start=start, end=end),
                       date_cols=list(table.date_cols))
    for col in table.int_cols:
        frame[col] = frame[col].astype("int64")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)          # the file appears only once it is complete
    return path, len(frame)


def download(years: list[int], tables: list[str] | None = None, db=None,
             data_dir: Path = DATA_DIR, force: bool = False) -> dict:
    """Fetch every requested (table, year). Returns {table: {year: rows}}."""
    own = db is None
    db = db or connect()
    counts: dict = {}
    try:
        for name in tables or list(TABLES):
            for year in years:
                path, rows = download_year(db, TABLES[name], year, data_dir, force)
                if rows is None:
                    rows = len(pd.read_parquet(path))
                    print("{:<7} {}  {:>10,} rows  (already on disk)".format(name, year, rows))
                else:
                    print("{:<7} {}  {:>10,} rows".format(name, year, rows))
                counts.setdefault(name, {})[year] = rows
    finally:
        if own:
            db.close()
    return counts


def load(table: str, years: list[int] | None = None,
         data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Read the yearly files of one table back into one frame.

    Only the names file can hold the same row in two years (a stretch spanning
    a year end); those exact repeats are download artefacts, not data
    duplicates, and one copy is kept. Every other table is returned as stored,
    so task 3 sees any duplicate CRSP actually has.
    """
    years = years or years_in_window()
    parts = [pd.read_parquet(chunk_path(table, y, data_dir)) for y in years
             if chunk_path(table, y, data_dir).exists()]
    if not parts:
        raise FileNotFoundError("no {} files for {} under {}".format(table, years, data_dir))
    frame = pd.concat(parts, ignore_index=True)
    if table == "names":
        frame = frame.drop_duplicates(ignore_index=True)
    return frame


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--year", type=int, action="append",
                   help="year to download (repeatable)")
    g.add_argument("--all", action="store_true",
                   help="every year from START_DATE to END_DATE")
    p.add_argument("--force", action="store_true",
                   help="download again even if the year's file exists")
    args = p.parse_args(argv)
    years = years_in_window() if args.all else args.year
    counts = download(years, force=args.force)
    print("\nrow counts")
    for name, by_year in counts.items():
        print("  {:<7} {:>12,}".format(name, sum(by_year.values())))


if __name__ == "__main__":
    main()
