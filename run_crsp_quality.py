"""Run the whole CRSP data section on one year and write docs/DATA_QUALITY.md.

    python run_crsp_quality.py --year 2025
    python run_crsp_quality.py --year 2025 --skip-poison     # quicker rerun

Downloads the year first if it is not on disk (needs a WRDS login). Then:
clean (tasks 3-9), rebuild returns (7), build the monthly universe through the
gatekeeper (10, 11), poison test (12), report (13). Exits 1 if any check fails.

The poison cutoff here is 1 July of the year, because POISON_CUTOFF
(2015-01-01) only tests something when the data has days on both sides of it.
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

from engine.crsp import loader, settings
from engine.crsp.pipeline import check_events, clean, load_raw
from engine.crsp.poison import PoisonError, data_section_run, poison_test
from engine.crsp.quality import Check, build_report, save_review_tables
from engine.crsp.universe_picker import build_universe, save_universe

REPORT = Path(__file__).resolve().parent / "docs" / "DATA_QUALITY.md"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--skip-poison", action="store_true",
                   help="leave the poison test out; the report says so")
    a = p.parse_args(argv)

    t0 = time.time()

    def say(text):
        print(f"[{time.time() - t0:4.0f}s] {text}", flush=True)

    if not all(loader.chunk_path(t, a.year).exists() for t in loader.TABLES):
        loader.download([a.year])
    raw = load_raw([a.year])
    say("loaded")
    cleaned = clean(raw)
    say("cleaned")
    rebuild = check_events(raw)
    say("returns rebuilt")
    universe = build_universe(cleaned.data)
    say("universe built")

    report = build_report(raw, cleaned, rebuild, universe, f"CRSP data quality, {a.year}")
    save_review_tables(cleaned, str(a.year))
    save_universe(universe)
    del cleaned, rebuild, universe          # a cleaned year is over 2 GB in memory
    gc.collect()
    say("counted")

    cutoff = f"{a.year}-07-01"
    if a.skip_poison:
        report.notes.append("The poison test was skipped in this run.")
    else:
        try:
            say(str(poison_test(data_section_run(cutoff), raw, cutoff)))
            report.checks.append(Check("Poison test: nothing reads the future", 0,
                                       f"cutoff {cutoff}"))
        except PoisonError as e:
            say(f"POISON TEST FAILED\n{e}")
            report.checks.append(Check("Poison test: nothing reads the future", 1,
                                       f"cutoff {cutoff}"))

    report.notes += [
        "Only this year was loaded, so every stock counts as new until it has "
        f"{settings.JUMP_WINDOW_DAYS} returns (about the end of March). That inflates "
        "the new-stock jump count.",
        "January has no universe list: it would need the December before.",
        "A delisting whose kind is not known already has a CRSP return, so no default "
        "was needed. One without a return would have stopped the run.",
        f"Missing delisting returns were filled with {settings.MISSING_DELIST_RETURN_DROPPED:.2f} "
        f"(dropped or shut down) or {settings.MISSING_DELIST_RETURN_MERGED:.2f} (bought or merged).",
    ]
    REPORT.write_text(report.to_markdown(), encoding="utf-8")
    say(f"wrote {REPORT.name}: {len(report.failures)} failure(s) in {len(report.checks)} checks")
    for c in report.failures:
        print(f"  FAILED: {c.name}: {c.problems:,}")
    return 1 if report.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
