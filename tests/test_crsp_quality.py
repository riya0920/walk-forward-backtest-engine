"""Task 13: the quality report counts what was planted, on hand-made tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.crsp.pipeline import RawTables, check_events, clean
from engine.crsp.quality import build_report, save_review_tables
from engine.crsp.universe_picker import build_universe

DAYS = pd.bdate_range("2025-01-01", "2025-03-31")
N = len(DAYS)


def stock(permno):
    """Flat at 10 every day: nothing to find."""
    return pd.DataFrame({
        "permno": permno, "permco": permno * 10, "dlycaldt": DAYS, "dlyprc": 10.0,
        "dlyprcflg": "TR", "dlyopen": 10.0, "dlyret": [np.nan] + [0.0] * (N - 1),
        "dlyretx": [np.nan] + [0.0] * (N - 1), "dlyvol": 1000.0, "shrout": 1000,
        "dlydelflg": "N"})


def raw_with(*stocks, delist=()):
    daily = pd.concat(stocks, ignore_index=True)
    names = pd.DataFrame([{
        "permno": p, "secinfostartdt": pd.Timestamp("2020-01-01"),
        "secinfoenddt": pd.Timestamp("2025-12-31"), "ticker": f"TICK{p}",
        "issuernm": f"COMPANY {p}", "securitynm": "COM", "primaryexch": "N", "siccd": 1000,
        "sharetype": "NS", "securitytype": "EQTY", "securitysubtype": "COM",
        "usincflg": "Y", "issuertype": "CORP"} for p in daily.permno.unique()])
    dist = pd.DataFrame({"permno": [1], "disexdt": [pd.Timestamp("2030-01-01")],
                         "distype": ["CD"], "disfacpr": [0.0], "disdivamt": [0.0]})
    return RawTables(daily, dist, pd.DataFrame(
        list(delist), columns=["permno", "deldlydt", "delactiontype"]), names)


def report(raw, size=1):
    c = clean(raw)
    return build_report(raw, c, check_events(raw), build_universe(c.data), "test",
                        universe_size=size), c


def problems(rep):
    return {c.name: c.problems for c in rep.failures}


def test_clean_data_has_no_failures_and_nothing_to_count():
    rep, _ = report(raw_with(stock(1), stock(2)), size=2)
    assert problems(rep) == {}
    for heading, label in [("Duplicates (task 3)", "exact repeats removed"),
                           ("Prices and returns (task 4)", "no-trade days"),
                           ("Gaps (task 5)", "separate gaps"),
                           ("Extreme jumps (task 6)", "days flagged"),
                           ("Delistings (task 8)", "delistings")]:
        assert rep.count(heading, label) == 0


def test_each_planted_problem_is_counted():
    a, b, c, e = stock(1), stock(2), stock(3), stock(4)
    a.loc[[5, 6], "dlyprcflg"] = "BA"                              # 2 no-trade days
    b.loc[20:22, ["dlyprc", "dlyret", "dlyretx"]] = np.nan         # a 3-day gap
    b.loc[30:44, ["dlyprc", "dlyret", "dlyretx"]] = np.nan         # a 15-day gap
    c = pd.concat([c, c.iloc[[10]]], ignore_index=True)            # 1 exact repeat
    e = e.iloc[:12].copy()                                         # dies, return missing
    e.loc[11, ["dlyprc", "dlyret", "dlyretx", "dlydelflg"]] = [0.0, np.nan, np.nan, "Y"]
    f = stock(5)                                                   # doubles in one day
    f.loc[50:, ["dlyprc", "dlyopen"]] = 20.0
    f.loc[50, ["dlyret", "dlyretx"]] = 1.0
    raw = raw_with(a, b, c, e, f, delist=[(4, DAYS[11], "GDR")])
    rep, _ = report(raw)

    assert rep.count("Prices and returns (task 4)", "no-trade days") == 2
    assert rep.count("Gaps (task 5)", "missing stock-days") == 18
    assert rep.count("Gaps (task 5)", "separate gaps") == 2
    assert rep.count("Gaps (task 5)", "gaps longer than 10 trading days") == 1
    assert rep.count("Gaps (task 5)", "stocks frozen at some point") == 1
    assert rep.count("Gaps (task 5)", "frozen stock-days") == 5
    assert rep.count("Duplicates (task 3)", "exact repeats removed") == 1
    assert rep.count("Extreme jumps (task 6)", "days flagged") == 1
    assert rep.count("Delistings (task 8)", "missing return, dropped or shut down") == 1
    assert rep.count("Delistings (task 8)", "missing return, bought or merged") == 0
    assert problems(rep) == {}               # all of these are handled, not failures


def test_an_impossible_return_and_an_unresolved_conflict_are_failures():
    a, b = stock(1), stock(2)
    a.loc[8, "dlyret"] = -1.5
    clash = b.iloc[[10, 10]].assign(dlyprc=[33.0, 44.0])           # neither fits 10.0
    b = pd.concat([b.drop(index=10), clash], ignore_index=True)
    rep, _ = report(raw_with(a, b))
    got = problems(rep)
    assert got["No return below -100%"] == 1
    assert got["No unresolved duplicate conflicts"] == 2
    assert got["Rebuilt returns match CRSP's"] == 1                # the -150% day
    assert "**FAIL**" in rep.to_markdown()


def test_a_missing_name_fails_on_a_trading_day_but_not_on_the_delisting_row():
    a, b = stock(1), stock(2).iloc[:12].copy()
    b.loc[11, ["dlyprc", "dlyret", "dlyretx", "dlydelflg"]] = [0.0, 0.0, 0.0, "Y"]
    raw = raw_with(a, b, delist=[(2, DAYS[11], "GLI")])
    end = raw.names["secinfoenddt"]
    raw.names["secinfoenddt"] = end.mask(raw.names.permno.eq(2), DAYS[10])
    assert problems(report(raw)[0]) == {}                          # only the delisting row
    raw.names["secinfoenddt"] = end.mask(raw.names.permno.eq(2), DAYS[9])
    assert problems(report(raw)[0]) == {"Every row has the name in force that day": 1}


def test_a_changed_or_lost_original_is_a_failure():
    raw = raw_with(stock(1), stock(2))
    c = clean(raw)
    c.data.loc[3, "dlyprc"] = 99.0
    c.data = c.data.drop(index=4)
    rep = build_report(raw, c, check_events(raw), build_universe(c.data), "test", universe_size=1)
    got = problems(rep)
    assert got["Original columns unchanged"] == 1
    assert got["Every downloaded row is accounted for"] == 1


def test_a_month_with_too_few_companies_is_a_failure():
    rep, _ = report(raw_with(stock(1), stock(2)), size=3)
    assert problems(rep) == {"Every month lists 3 companies": 2}   # February and March


def test_the_report_holds_counts_only_and_rows_go_to_the_review_folder(tmp_path):
    f = stock(54321)
    f.loc[50:, "dlyprc"] = 77.25
    f.loc[50, ["dlyret", "dlyretx"]] = 6.725
    rep, c = report(raw_with(f))
    text = rep.to_markdown()
    for secret in ("54321", "TICK", "COMPANY", "77.25", "6.725"):
        assert secret not in text
    paths = save_review_tables([c], "2025", data_dir=tmp_path)
    assert {p.parent.name for p in paths} == {"review"}
    assert pd.read_parquet(paths[0])["permno"].tolist() == [54321]
