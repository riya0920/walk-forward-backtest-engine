"""Loader plumbing on a fake WRDS connection: no network, no licensed data.

What these pin down: yearly files are written whole or not at all, a rerun
skips years already on disk (so a dropped connection does not restart
everything), the year is clamped to the sample window, and the names file's
year-boundary repeats are collapsed on read while other tables are not.
"""
from __future__ import annotations

import pandas as pd
import pytest

from engine.crsp import loader


class FakeDb:
    def __init__(self, frames: dict[str, pd.DataFrame], fail_on: str | None = None):
        self.frames = frames
        self.fail_on = fail_on
        self.queries: list[str] = []

    def raw_sql(self, sql, date_cols=None):
        self.queries.append(sql)
        for source, frame in self.frames.items():
            if source in sql:
                if self.fail_on == source:
                    raise ConnectionError("connection dropped")
                return frame.copy()
        raise AssertionError("unexpected query")

    def close(self):
        pass


def _daily():
    return pd.DataFrame({
        "permno": [10001.0, 10001.0], "permco": [500.0, 500.0],
        "dlycaldt": pd.to_datetime(["2025-01-02", "2025-01-03"]),
        "dlyprc": [10.0, 10.5], "dlyret": [None, 0.05],
    })


def test_year_bounds_clamped_to_window():
    assert loader.year_bounds(2000, "2000-03-15", "2025-12-31") == ("2000-03-15", "2000-12-31")
    assert loader.year_bounds(2025, "2000-01-01", "2025-06-30") == ("2025-01-01", "2025-06-30")
    with pytest.raises(ValueError):
        loader.year_bounds(1999, "2000-01-01", "2025-12-31")


def test_query_uses_the_year_and_permno_is_integer(tmp_path):
    db = FakeDb({"crsp.dsf_v2": _daily()})
    path, rows = loader.download_year(db, loader.DAILY, 2025, tmp_path)
    assert rows == 2
    assert "'2025-01-01' and '2025-12-31'" in db.queries[0]
    stored = pd.read_parquet(path)
    assert stored["permno"].dtype == "int64"
    assert list(stored.columns) == list(_daily().columns)   # no column renamed or dropped


def test_rerun_skips_years_already_on_disk(tmp_path):
    db = FakeDb({"crsp.dsf_v2": _daily()})
    loader.download_year(db, loader.DAILY, 2025, tmp_path)
    _, rows = loader.download_year(db, loader.DAILY, 2025, tmp_path)
    assert rows is None and len(db.queries) == 1


def test_dropped_connection_leaves_no_partial_file(tmp_path):
    good = FakeDb({"crsp.dsf_v2": _daily()})
    loader.download_year(good, loader.DAILY, 2024, tmp_path)
    bad = FakeDb({"crsp.dsf_v2": _daily()}, fail_on="crsp.dsf_v2")
    with pytest.raises(ConnectionError):
        loader.download_year(bad, loader.DAILY, 2025, tmp_path)
    assert loader.chunk_path("daily", 2024, tmp_path).exists()      # finished year kept
    assert not loader.chunk_path("daily", 2025, tmp_path).exists()  # failed year absent
    assert not list((tmp_path / "daily").glob("*.tmp"))


def test_names_spanning_a_year_end_appear_once_on_read(tmp_path):
    names = pd.DataFrame({
        "permno": [10001], "permco": [500],
        "secinfostartdt": pd.to_datetime(["2020-01-01"]),
        "secinfoenddt": pd.to_datetime(["2025-12-31"]),
        "ticker": ["AAA"],
    })
    db = FakeDb({"crsp.stksecurityinfohist": names})
    for y in (2024, 2025):
        loader.download_year(db, loader.NAMES, y, tmp_path)
    assert len(loader.load("names", [2024, 2025], tmp_path)) == 1


def test_daily_repeats_are_not_hidden_on_read(tmp_path):
    """Task 3 must see real duplicates, so load() must not drop them."""
    dup = pd.concat([_daily(), _daily().iloc[[0]]], ignore_index=True)
    db = FakeDb({"crsp.dsf_v2": dup})
    loader.download_year(db, loader.DAILY, 2025, tmp_path)
    assert len(loader.load("daily", [2025], tmp_path)) == 3
