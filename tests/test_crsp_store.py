"""Cleaning in batches gives exactly what cleaning everything at once gives,
on hand-made tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.crsp import loader, settings
from engine.crsp.pipeline import RawTables, check_events, clean
from engine.crsp.quality import add_counts, add_universe, build_report, count_cleaning
from engine.crsp.store import (StoreError, _fixed_types, build_store, load_clean,
                               permno_batches, scan, store_path, stored_calendar)
from engine.crsp.universe_picker import build_universe, build_universe_from_store

DAYS = pd.bdate_range("2023-10-02", "2024-03-29")
YEARS = [2023, 2024]
T = pd.Timestamp


def make_raw():
    rng = np.random.default_rng(3)
    frames = []
    for permno in range(1, 7):
        n = len(DAYS)
        r = rng.normal(0, 0.02, n)
        r[90] = 0.6                                         # a jump to flag
        price = 10 * permno * np.cumprod(1 + r)
        frames.append(pd.DataFrame({
            "permno": permno, "permco": (permno + 1) // 2, "dlycaldt": DAYS, "dlyprc": price,
            "dlyprcflg": "TR", "dlyopen": price, "dlyret": np.where(np.arange(n) == 0, np.nan, r),
            "dlyretx": np.where(np.arange(n) == 0, np.nan, r), "dlyvol": 1000.0,
            "shrout": 1000 * permno, "dlydelflg": "N"}))
    a, b, c, d, e, f = frames
    b = b.drop(index=range(60, 75))                         # 15 days with no row, over New Year
    c = pd.concat([c, c.iloc[[5]]])                         # an exact repeat
    d = d.iloc[:80].copy()                                  # delisted, return missing
    d.loc[79, ["dlyprc", "dlyret", "dlyretx", "dlydelflg"]] = [0.0, np.nan, np.nan, "Y"]
    # one day on which only stock 6 has a row: still a trading day for the others
    lonely = DAYS[100]
    a, b, c, e = (x[x.dlycaldt != lonely] for x in (a, b, c, e))
    daily = pd.concat([a, b, c, d, e, f], ignore_index=True)

    def name(p, start, end, ticker):
        return {"permno": p, "permco": (p + 1) // 2, "secinfostartdt": T(start),
                "secinfoenddt": T(end), "ticker": ticker, "issuernm": ticker, "securitynm": "COM",
                "primaryexch": "N", "siccd": 1000, "sharetype": "NS", "securitytype": "EQTY",
                "securitysubtype": "COM", "usincflg": "Y", "issuertype": "CORP"}
    names = pd.DataFrame([name(p, "2020-01-01", "2024-12-31", f"T{p}") for p in range(1, 6)]
                         + [name(6, "2020-01-01", "2024-01-10", "OLD"),
                            name(6, "2024-01-11", "2024-12-31", "NEW")])
    delist = pd.DataFrame({"permno": [4], "deldlydt": [DAYS[79]], "delactiontype": ["GDR"],
                           "delistingdt": [DAYS[78]]})
    dist = pd.DataFrame({"permno": [1], "disexdt": [DAYS[90]], "distype": ["CD"],
                         "disfacpr": [0.0], "disdivamt": [0.0]})
    return {"daily": daily, "names": names, "delist": delist, "dist": dist}


@pytest.fixture
def data_dir(tmp_path):
    """The hand-made tables, saved the way the loader saves CRSP's."""
    raw = make_raw()
    for y in YEARS:
        part = {
            "daily": raw["daily"][raw["daily"].dlycaldt.dt.year == y],
            "names": raw["names"][(raw["names"].secinfostartdt <= T(y, 12, 31))
                                  & (raw["names"].secinfoenddt >= T(y, 1, 1))],
            "delist": raw["delist"][raw["delist"].delistingdt.dt.year == y],
            "dist": raw["dist"][raw["dist"].disexdt.dt.year == y]}
        for table, frame in part.items():
            path = loader.chunk_path(table, y, tmp_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(path, index=False)
    return tmp_path


def load_all(data_dir):
    return RawTables(**{t: loader.load(t, YEARS, data_dir)
                        for t in ("daily", "dist", "delist", "names")})


@pytest.mark.parametrize("batch_rows", [1, 250, 10**9])
def test_batches_give_exactly_the_same_data_as_one_go(data_dir, batch_rows):
    raw = load_all(data_dir)
    whole = _fixed_types(clean(raw).data, raw.daily)
    store = build_store(YEARS, data_dir, batch_rows)
    pd.testing.assert_frame_equal(load_clean(store, YEARS), whole, check_exact=True)
    assert whole["row_added"].any() and whole["frozen"].any() and whole["jump_flag"].any()


def test_a_batch_uses_every_stocks_trading_days_not_just_its_own(data_dir):
    store = build_store(YEARS, data_dir, batch_rows=1)       # one stock per batch
    x = load_clean(store, YEARS)
    one = x[(x.permno == 1) & (x.dlycaldt == DAYS[100])]
    assert len(one) == 1 and one["row_added"].item()         # only stock 6 traded that day
    assert list(stored_calendar(store, YEARS)) == list(DAYS)


def test_history_carries_over_the_year_end(data_dir):
    x = load_clean(build_store(YEARS, data_dir, 1), [2024])
    first = x[(x.permno == 1)].iloc[0]
    assert first["dlycaldt"].year == 2024 and first["ret_history_days"] == 64


def test_batches_hold_whole_stocks():
    rows = pd.Series([300, 300, 500, 100, 900], index=[10, 11, 20, 30, 40])
    assert permno_batches(rows, 600) == [(10, 11), (20, 30), (40, 40)]


def test_report_counts_added_over_batches_match_one_go(data_dir):
    raw = load_all(data_dir)
    c = clean(raw)
    whole = build_report(raw, c, check_events(raw), build_universe(c.data), "t", universe_size=3)
    total = None

    def count(r, cl):
        nonlocal total
        total = add_counts(total, count_cleaning(r, cl, check_events(r), "t"))

    store = build_store(YEARS, data_dir, 1, on_batch=count)
    add_universe(total, build_universe_from_store(store, YEARS), stored_calendar(store, YEARS), 3)
    assert total.to_markdown() == whole.to_markdown()


def test_universe_from_the_store_is_the_same(data_dir):
    want = build_universe(clean(load_all(data_dir)).data)
    got = build_universe_from_store(build_store(YEARS, data_dir, 250), YEARS)
    assert got["month"].nunique() == 5                       # Nov 2023 to Mar 2024
    pd.testing.assert_frame_equal(got, want, check_dtype=False)


def test_only_the_columns_and_dates_asked_for_are_read(data_dir):
    store = build_store(YEARS, data_dir, 250)
    x = load_clean(store, YEARS, columns=["permno", "dlycaldt", "price"], dates=[DAYS[3], DAYS[95]])
    assert list(x.columns) == ["permno", "dlycaldt", "price"]
    assert set(x.dlycaldt) == {DAYS[3], DAYS[95]}


def test_a_skipped_or_missing_year_is_refused(data_dir):
    with pytest.raises(ValueError, match="follow each other"):
        build_store([2023, 2025], data_dir)
    with pytest.raises(FileNotFoundError, match="not downloaded"):
        build_store([2023, 2024, 2025], data_dir)


def test_an_interrupted_run_leaves_the_old_store_alone(data_dir):
    store = build_store(YEARS, data_dir, 250)
    before = load_clean(store, YEARS)

    def stop(raw, cleaned):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        build_store(YEARS, data_dir, 250, on_batch=stop)
    pd.testing.assert_frame_equal(load_clean(store, YEARS), before)


def test_incomplete_or_out_of_date_stores_are_refused(data_dir, monkeypatch):
    with pytest.raises(StoreError, match="no complete"):
        load_clean(store_path(YEARS, data_dir), YEARS)
    store = build_store(YEARS, data_dir)
    with pytest.raises(StoreError, match="does not cover"):
        load_clean(store, [2022])
    monkeypatch.setattr(settings, "MAX_GAP_DAYS", 5)
    with pytest.raises(StoreError, match="MAX_GAP_DAYS"):
        load_clean(store, YEARS)


def test_scan_counts_rows_and_trading_days(data_dir):
    calendar, rows = scan(YEARS, data_dir)
    assert list(calendar) == list(DAYS)
    assert rows.loc[4] == 80 and rows.loc[6] == len(DAYS)
