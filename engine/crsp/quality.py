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


def build_report(raw: RawTables, cleaned: Cleaned, rebuild: RebuildResult,
                 universe: pd.DataFrame, title: str,
                 max_gap_days: int = settings.MAX_GAP_DAYS,
                 universe_size: int = settings.UNIVERSE_SIZE) -> QualityReport:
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
            ("stocks (permno) in the daily file", raw.daily["permno"].nunique()),
            ("trading days", raw.daily[DATE].nunique())]),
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
        ("Monthly universe (task 11)", [
            ("months built", universe["month"].nunique()),
            ("companies listed, all months", len(universe))]),
    ]

    kept = d[~d["row_added"]]
    unaccounted = len(raw.daily) - len(kept) - len(cleaned.duplicates) - len(cleaned.review)
    # the first month has no month before it, so it has no list
    expected = pd.period_range(raw.daily[DATE].min(), raw.daily[DATE].max(), freq="M")[1:]
    per_month = universe.groupby(pd.DatetimeIndex(universe["month"]).to_period("M")).size()
    short = int((per_month.reindex(expected, fill_value=0) < universe_size).sum())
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
        Check("Every row has the name in force that day", int((~d["name_found"]).sum())),
        Check(f"Every month lists {universe_size} companies", short),
        Check("No company listed twice in a month",
              int(universe.duplicated(["month", "permco"]).sum())),
    ]
    return rep


def save_review_tables(cleaned: Cleaned, label: str, data_dir: Path = DATA_DIR) -> list[Path]:
    """The rows behind the counts, for a human. Git-ignored: these are CRSP data."""
    folder = Path(data_dir) / "review"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, frame in (("jump_review", cleaned.jump_review),
                        ("duplicates", cleaned.duplicates),
                        ("duplicate_review", cleaned.review)):
        path = folder / f"{name}_{label}.parquet"
        frame.to_parquet(path, index=False)
        paths.append(path)
    return paths
