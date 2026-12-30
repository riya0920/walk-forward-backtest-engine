"""Task 12: the poison test, on hand-made tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.crsp.pipeline import RawTables
from engine.crsp.poison import (Output, PoisonError, data_section_run, poison_daily,
                                poison_test)

DAYS = pd.bdate_range("2024-11-01", "2025-03-31")
CUTOFF = pd.Timestamp("2025-02-01")


def raw_tables() -> RawTables:
    rng = np.random.default_rng(7)
    rows = []
    for permno, permco, start in ((1, 10, 20.0), (2, 10, 5.0), (3, 30, 50.0), (4, 40, 8.0)):
        price = start
        for i, d in enumerate(DAYS):
            r = rng.normal(0, 0.02)
            price *= 1 + r
            rows.append({"permno": permno, "permco": permco, "dlycaldt": d,
                         "dlyprc": price, "dlyprcflg": "TR", "dlyopen": price * 0.99,
                         "dlyret": np.nan if i == 0 else r, "dlyretx": np.nan if i == 0 else r,
                         "dlyvol": 1000.0 + i, "shrout": 1000 * permno, "dlydelflg": "N"})
    daily = pd.DataFrame(rows)
    dist = pd.DataFrame({"permno": [3], "disexdt": [pd.Timestamp("2025-01-15")],
                         "distype": ["CD"], "disfacpr": [0.0], "disdivamt": [0.1]})
    delist = pd.DataFrame(columns=["permno", "deldlydt", "delactiontype"])
    names = pd.DataFrame([{
        "permno": p, "secinfostartdt": pd.Timestamp("2020-01-01"),
        "secinfoenddt": pd.Timestamp("2025-12-31"), "ticker": f"T{p}", "issuernm": f"CO {p}",
        "securitynm": "COM", "primaryexch": "N", "siccd": 1000, "sharetype": "NS",
        "securitytype": "EQTY", "securitysubtype": "COM", "usincflg": "Y",
        "issuertype": "CORP"} for p in (1, 2, 3, 4)])
    return RawTables(daily, dist, delist, names)


def test_poison_changes_only_prices_and_returns_on_or_after_the_cutoff():
    raw = raw_tables()
    out = poison_daily(raw.daily, CUTOFF)
    before = raw.daily.dlycaldt < CUTOFF
    pd.testing.assert_frame_equal(out[before], raw.daily[before])
    after = out[~before]
    for col in ("dlyprc", "dlyopen", "dlyret", "dlyretx"):
        assert not np.allclose(after[col], raw.daily.loc[~before, col])
        assert after[col].notna().all()
    pd.testing.assert_series_equal(after["shrout"], raw.daily.loc[~before, "shrout"])
    assert raw.daily.equals(raw_tables().daily)          # input left alone


def test_data_section_passes():
    report = poison_test(data_section_run(CUTOFF), raw_tables(), CUTOFF)
    assert report.rows_compared["gatekeeper_days"] > 0
    assert report.rows_compared["universe"] > 0


def test_fails_on_a_pipeline_peek_and_shows_the_rows():
    with pytest.raises(PoisonError) as e:
        poison_test(data_section_run(CUTOFF, peek="pipeline"), raw_tables(), CUTOFF)
    msg = str(e.value)
    assert "[gatekeeper_days]" in msg and "tomorrow_price" in msg
    assert "2025-01-31" in msg                   # the last day before the cutoff


def test_fails_on_a_universe_peek():
    # the "January" list is labelled as known on December 31 but is really
    # built from January 31, which is poisoned
    with pytest.raises(PoisonError, match=r"\[universe\]"):
        poison_test(data_section_run(CUTOFF, peek="universe"),
                    raw_tables(), pd.Timestamp("2025-01-01"))


def toy_run(fill):
    """A stand-in for any engine: one output per day, known that day."""
    def run(raw):
        p = raw.daily[raw.daily.permno == 1].set_index("dlycaldt")["dlyprc"].astype(float)
        p = p.where(p.index.dayofweek != 2)          # pretend Wednesdays are missing
        filled = p.ffill() if fill == "past" else p.bfill()
        frame = filled.rename("value").reset_index()
        return {"signal": Output(frame, frame["dlycaldt"])}
    return run


def test_any_system_can_be_tested_forward_fill_passes():
    poison_test(toy_run("past"), raw_tables(), CUTOFF)


def test_any_system_can_be_tested_backward_fill_fails():
    with pytest.raises(PoisonError, match=r"\[signal\]"):
        poison_test(toy_run("future"), raw_tables(), pd.Timestamp("2025-01-30"))
