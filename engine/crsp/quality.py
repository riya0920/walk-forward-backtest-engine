"""The data quality report (task 13).

Counts what every cleaning step found and runs a list of pass/fail checks.
The report holds COUNTS ONLY: no permno, ticker, price or return, because it is
committed to a public repo and CRSP data is licensed. The rows behind the
counts (the jump review, unresolved duplicates) are saved separately under
data/crsp/review/, which git ignores.

A count is not a failure. No-trade days, gaps and jump flags are normal and
handled; a failed CHECK means something the pipeline could not explain.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import settings
from .checks import KEY
from .events import RebuildResult
from .loader import DATA_DIR
from .missing import trading_calendar
from .pipeline import Cleaned, RawTables

DATE = "dlycaldt"


@dataclass
class Check:
    name: str
    problems: int
    note: str = ""

    @property
    def passed(self) -> bool:
        return self.problems == 0


@dataclass
class QualityReport:
    title: str
    sections: list = field(default_factory=list)     # (heading, [(label, count)])
    checks: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    @property
    def failures(self) -> list:
        return [c for c in self.checks if not c.passed]

    def count(self, heading: str, label: str) -> int:
        return dict(dict(self.sections)[heading])[label]

    def to_markdown(self) -> str:
        n = len(self.failures)
        out = [f"# {self.title}", "",
               "Counts only, no CRSP rows. Written by `run_crsp_quality.py`.", "",
               f"**Failures: {n}** of {len(self.checks)} checks.", "",
               "## Checks", "", "| Check | Problems | Result |", "|---|---:|---|"]
        for c in self.checks:
            note = f" ({c.note})" if c.note else ""
            out.append(f"| {c.name}{note} | {c.problems:,} | {'pass' if c.passed else '**FAIL**'} |")
        for heading, rows in self.sections:
            out += ["", f"## {heading}", "", "| | Count |", "|---|---:|"]
            out += [f"| {label} | {count:,} |" for label, count in rows]
        if self.notes:
            out += ["", "## Notes", ""] + [f"- {n}" for n in self.notes]
        return "\n".join(out) + "\n"


def _altered_rows(raw: pd.DataFrame, kept: pd.DataFrame) -> int:
    """Kept rows whose original columns are not, value for value, a raw row."""
    cols = list(raw.columns)
    before = pd.util.hash_pandas_object(raw, index=False)
    after = pd.util.hash_pandas_object(kept[cols].astype(raw.dtypes.to_dict()), index=False)
    return int((~after.isin(before)).sum())


def count_cleaning(raw: RawTables, cleaned: Cleaned, rebuild: RebuildResult, title: str,
                   max_gap_days: int = settings.MAX_GAP_DAYS) -> QualityReport:
    """What the cleaning found. Every number is a count over whole stocks, so
    the counts of separate batches of stocks can be added up."""
    d, jr = cleaned.data, cleaned.jump_review
    rep = QualityReport(title)
    reason = cleaned.duplicates["dup_reason"]
    gone = d[d["delisted"]]
    missing_ret = gone["delist_ret_missing"]
    status = rebuild.checked["rebuild_status"]
    tickers = d.dropna(subset=["ticker"]).groupby("permno")["ticker"].nunique()

    rep.sections = [
        ("Rows downloaded", [
            ("daily", len(raw.daily)), ("names", len(raw.names)),
            ("delistings", len(raw.delist)), ("distributions", len(raw.dist)),
            ("stocks (permno) in the daily file", raw.daily["permno"].nunique())]),
        ("Duplicates (task 3)", [
            ("exact repeats removed", int(reason.eq("exact_repeat").sum())),
            ("conflicting rows removed", int(reason.eq("conflict_rejected").sum())),
            ("rows sent to review, no clear match", len(cleaned.review))]),
        ("Prices and returns (task 4)", [
            ("no-trade days", int(d["no_trade"].sum())),
            ("missing or zero prices", int((d["price_missing"] & ~d["row_added"]).sum())),
            ("returns below -100%", int(d["ret_error"].sum()))]),
        ("Gaps (task 5)", [
            ("missing stock-days", int(d["day_missing"].sum())),
            ("of those, days with no CRSP row at all", int(d["row_added"].sum())),
            ("separate gaps", int(d["gap_days"].eq(1).sum())),
            (f"gaps longer than {max_gap_days} trading days",
             int(d["gap_days"].eq(max_gap_days + 1).sum())),
            ("stocks frozen at some point", d.loc[d["frozen"], "permno"].nunique()),
            ("frozen stock-days", int(d["frozen"].sum()))]),
        ("Extreme jumps (task 6)", [
            ("days flagged", len(jr)),
            ("by the usual-move rule", int(jr["rule"].eq("wobble").sum())),
            ("by the new-stock rule", int(jr["rule"].eq("new_stock").sum())),
            ("flagged on a split day", int(jr["split_today"].sum())),
            ("bounced back the next day", int(jr["bounced_back"].fillna(False).sum()))]),
        ("Returns rebuilt from prices, splits and dividends (task 7)", [
            ("match", int(status.eq("match").sum())),
            ("mismatch", int(status.eq("mismatch").sum())),
            ("cannot rebuild (paid in other securities)", int(status.eq("cant_rebuild").sum())),
            ("nothing to compare", int(status.eq("no_compare").sum()))]),
        ("Delistings (task 8)", [
            ("delistings", len(gone)),
            ("dropped or shut down", int(gone["delist_type"].eq("dropped").sum())),
            ("bought or merged", int(gone["delist_type"].eq("merged").sum())),
            ("kind not known", int(gone["delist_type"].eq("unmapped").sum())),
            ("missing return, dropped or shut down",
             int((missing_ret & gone["delist_type"].eq("dropped")).sum())),
            ("missing return, bought or merged",
             int((missing_ret & gone["delist_type"].eq("merged")).sum()))]),
        ("Names (task 9)", [
            ("stocks whose ticker changed", int(tickers.gt(1).sum()))]),
    ]

    kept = d[~d["row_added"]]
    unaccounted = len(raw.daily) - len(kept) - len(cleaned.duplicates) - len(cleaned.review)
    # reindex, not map: with no delistings at all this must still be a date column
    ended = gone.groupby("permno")[DATE].min().reindex(d["permno"])
    later = d[DATE].to_numpy() > ended.to_numpy()
    rep.checks = [
        Check("Every downloaded row is accounted for", abs(unaccounted)),
        Check("Original columns unchanged", _altered_rows(raw.daily, kept)),
        Check("One row per stock and day", int(d.duplicated(list(KEY)).sum())),
        Check("No unresolved duplicate conflicts", len(cleaned.review)),
        Check("No return below -100%", int(d["ret_error"].sum())),
        Check("Rebuilt returns match CRSP's", len(rebuild.mismatches),
              f"tolerance {settings.REBUILD_TOLERANCE}"),
        Check("Every delisting has a return to use", int(gone["delist_return_used"].isna().sum())),
        Check("No rows after a stock's delisting", int(later.sum())),
        # a delisting row is an event, not a trading day (as in tasks 4 and 5)
        Check("Every row has the name in force that day",
              int((~d["name_found"] & ~d["delisted"]).sum()), "delisting rows skipped"),
    ]
    return rep


def add_counts(total: QualityReport | None, part: QualityReport) -> QualityReport:
    """Add one batch's counts to the running total."""
    if total is None:
        return part
    total.sections = [(h, [(label, a + b) for (label, a), (_, b) in zip(rows, more)])
                      for (h, rows), (_, more) in zip(total.sections, part.sections)]
    total.checks = [Check(a.name, a.problems + b.problems, a.note)
                    for a, b in zip(total.checks, part.checks)]
    return total


def add_universe(rep: QualityReport, universe: pd.DataFrame, calendar: pd.DatetimeIndex,
                 universe_size: int = settings.UNIVERSE_SIZE) -> QualityReport:
    """The parts that look across all stocks at once: trading days and the
    monthly lists."""
    # the first month has no month before it, so it has no list
    expected = pd.period_range(calendar.min(), calendar.max(), freq="M")[1:]
    per_month = universe.groupby(pd.DatetimeIndex(universe["month"]).to_period("M")).size()
    short = int((per_month.reindex(expected, fill_value=0) < universe_size).sum())
    rep.sections[0][1].append(("trading days", len(calendar)))
    rep.sections.append(("Monthly universe (task 11)", [
        ("months built", universe["month"].nunique()),
        ("companies listed, all months", len(universe))]))
    rep.checks += [
        Check(f"Every month lists {universe_size} companies", short),
        Check("No company listed twice in a month",
              int(universe.duplicated(["month", "permco"]).sum()))]
    return rep


def build_report(raw: RawTables, cleaned: Cleaned, rebuild: RebuildResult,
                 universe: pd.DataFrame, title: str,
                 universe_size: int = settings.UNIVERSE_SIZE) -> QualityReport:
    """The whole report at once, for data that fits in memory."""
    return add_universe(count_cleaning(raw, cleaned, rebuild, title), universe,
                        trading_calendar(raw.daily), universe_size)


def save_review_tables(batches: list[Cleaned], label: str,
                       data_dir: Path = DATA_DIR) -> list[Path]:
    """The rows behind the counts, for a human, from one or more batches (only
    their side tables are used). Git-ignored: these are CRSP data."""
    folder = Path(data_dir) / "review"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, field_name in (("jump_review", "jump_review"), ("duplicates", "duplicates"),
                             ("duplicate_review", "review")):
        parts = [getattr(b, field_name) for b in batches]
        frame = pd.concat([p for p in parts if len(p)] or parts[:1], ignore_index=True)
        path = folder / f"{name}_{label}.parquet"
        frame.to_parquet(path, index=False)
        paths.append(path)
    return paths
