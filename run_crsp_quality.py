"""Run the whole CRSP data section and write the data quality report.

    python run_crsp_quality.py --year 2025                 # docs/DATA_QUALITY.md
    python run_crsp_quality.py --year 2025 --skip-poison   # quicker rerun
    python run_crsp_quality.py --all                       # START_DATE to END_DATE

Downloads any year that is not on disk (needs a WRDS login). Then: clean a batch
of stocks at a time (tasks 3-9) and rebuild returns (7), build the monthly
universe through the gatekeeper (10, 11), poison test (12), report (13). Exits 1
if any check fails.

The cleaned data and the monthly lists stay on disk, in one folder per range of
years under data/crsp/clean/, for the engine to read.

The poison test holds everything in memory twice, so with --all it runs on the
year before and the year of POISON_CUTOFF only. With --year it uses 1 July,
because a cutoff only tests something when the data has days on both sides.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

from engine.crsp import loader, settings
from engine.crsp.pipeline import check_events, load_raw
from engine.crsp.poison import PoisonError, data_section_run, poison_test
from engine.crsp.quality import (Check, add_counts, add_universe, count_cleaning,
                                 save_review_tables)
from engine.crsp.store import build_store, stored_calendar
from engine.crsp.universe_picker import build_universe_from_store, save_universe

DOCS = Path(__file__).resolve().parent / "docs"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--year", type=int)
    g.add_argument("--all", action="store_true", help="every year from START_DATE to END_DATE")
    p.add_argument("--skip-poison", action="store_true",
                   help="leave the poison test out; the report says so")
    a = p.parse_args(argv)
    years = loader.years_in_window() if a.all else [a.year]
    label = f"{years[0]}-{years[-1]}" if a.all else str(a.year)

    t0 = time.time()

    def say(text):
        print(f"[{time.time() - t0:4.0f}s] {text}", flush=True)

    absent = [y for y in years
              if not all(loader.chunk_path(t, y).exists() for t in loader.TABLES)]
    if absent:
        loader.download(absent)

    report, side_tables = None, []

    def count(raw, cleaned):
        nonlocal report
        report = add_counts(report, count_cleaning(raw, cleaned, check_events(raw),
                                                   f"CRSP data quality, {label}"))
        side_tables.append(replace(cleaned, data=None))      # keep only the small tables

    store = build_store(years, on_batch=count, say=say)
    universe = build_universe_from_store(store, years)
    say("universe built")
    add_universe(report, universe, stored_calendar(store, years))
    save_review_tables(side_tables, label)
    save_universe(universe, store)      # next to the cleaned data it was built from

    if a.skip_poison:
        report.notes.append("The poison test was skipped in this run.")
    else:
        cutoff = settings.POISON_CUTOFF if a.all else f"{a.year}-07-01"
        around = [pd.Timestamp(cutoff).year - 1, pd.Timestamp(cutoff).year] if a.all else years
        check = Check("Poison test: nothing reads the future", 0,
                      f"cutoff {cutoff}, data {around[0]} to {around[-1]}")
        try:
            say(str(poison_test(data_section_run(cutoff), load_raw(around), cutoff)))
        except PoisonError as e:
            say(f"POISON TEST FAILED\n{e}")
            check.problems = 1
        report.checks.append(check)

    report.notes += [
        f"Every stock counts as new until it has {settings.JUMP_WINDOW_DAYS} returns, and the "
        f"data starts in January {years[0]}. That inflates the new-stock jump count until "
        f"about the end of March {years[0]}.",
        f"January {years[0]} has no universe list: it would need the December before.",
        "A delisting whose kind is not known already has a CRSP return, so no default "
        "was needed. One without a return would have stopped the run.",
        f"Missing delisting returns were filled with {settings.MISSING_DELIST_RETURN_DROPPED:.2f} "
        f"(dropped or shut down) or {settings.MISSING_DELIST_RETURN_MERGED:.2f} (bought or merged).",
    ]
    path = DOCS / ("DATA_QUALITY_ALL.md" if a.all else "DATA_QUALITY.md")
    path.write_text(report.to_markdown(), encoding="utf-8")
    say(f"wrote {path.name}: {len(report.failures)} failure(s) in {len(report.checks)} checks")
    for c in report.failures:
        print(f"  FAILED: {c.name}: {c.problems:,}")
    return 1 if report.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
