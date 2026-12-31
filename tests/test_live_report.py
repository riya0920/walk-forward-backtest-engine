"""The results page for a free year, on a made-up market, and the lock on 2026."""
from __future__ import annotations

import pandas as pd
import pytest

from engine import walkforward as wf
from engine.cross_section import Momentum, Past
from engine.crsp import settings, tbill
from engine.live import report
from tests.test_walkforward import make, small  # noqa: F401  (a fixture)

VERSIONS = [Momentum(3, names=5), Momentum(6, names=5)]


@pytest.fixture
def ran(small, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "VAR_WINDOW_DAYS", 100)
    monkeypatch.setattr(settings, "VAR_RECENT_FIRST_DAY", "2005-05-01")
    market = make()
    past = Past(market)
    walk = wf.walk_forward(market, VERSIONS, past=past, first_test="2005-01")
    return market, past, walk


def test_both_estimates_are_made_at_the_close_before(ran):
    market, past, walk = ran
    days = report.risk_days(market, past, walk, VERSIONS)
    assert days["result"].equals(walk.test.returns.rename("result").rename_axis("date"))
    assert (days["no_costs"] >= days["result"]).all() and (days["no_costs"] > days["result"]).any()
    late = days.index >= "2005-05-01"
    assert days.loc[late, "second_var_95%"].notna().all() and days.loc[~late, "second_var_95%"].isna().all()
    ratio = days.loc[late, "second_var_95%"] / days.loc[late, "var_95%"]
    assert ratio.to_numpy() == pytest.approx(days.loc[late, "second_roughness"].to_numpy())
    # garbage prices from a later day on change no estimate made before it
    junk = make(garbage_from=pd.Timestamp("2005-06-15"))
    again = report.risk_days(junk, Past(junk), walk_like(junk), VERSIONS)
    same = days.index <= "2005-06-15"
    pd.testing.assert_series_equal(again["second_var_99%"][same], days["second_var_99%"][same])


def walk_like(market):
    return wf.walk_forward(market, VERSIONS, past=Past(market), first_test="2005-01")


def test_each_version_is_judged_on_its_own_kind_of_result():
    index = pd.bdate_range("2026-01-01", periods=100)
    days = pd.DataFrame({"result": -0.021, "no_costs": -0.019, "var_95%": 0.02, "es_95%": 0.03,
                         "second_var_95%": 0.018, "second_es_95%": 0.025}, index=index)
    days.iloc[5:, :2] = 0.0
    rows = report.risk_rows(days, "Momentum", 0.95)
    assert [r["days past the line"] for r in rows] == ["5 of 100", "0 of 100", "5 of 100"]
    assert rows[2]["expected shortfall said"] == "2.50%" and rows[2]["real average"] == "1.90%"
    assert rows[1]["real average"] == ""                                # no such day: nothing to average


def make_page(ran, waiting, practice):
    market, past, walk = ran
    gone = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC"], "last_day": pd.Timestamp("2005-02-01"),
                         "kind": ["bought", "bought", "unknown"], "return_used": [0.05, 0.0, None],
                         "terms_found": [True, False, False]})
    lists = pd.DataFrame({"month": pd.to_datetime(["2005-01-01", "2005-02-01"]), "permno": [1, 900001]})
    span = (walk.choices.test_from.iloc[0], walk.choices.test_to.iloc[-1])
    bills = wf.in_months(market.cash_rate, tuple(pd.Period(m, "M") for m in span))
    return report.page("Title", {"Momentum": walk}, wf.buy_and_hold_spy(market, *span), bills, market.cash_rate,
                       {"Momentum": report.risk_days(market, past, walk, VERSIONS)}, gone, lists, lists.iloc[1:],
                       waiting, 2, practice)


def test_the_page_says_when_it_is_not_checked_and_that_it_is_early(ran):
    text = make_page(ran, waiting=3, practice=False)
    assert "**Not checked yet.** 3 days" in text and "**early**" in text
    assert "1 of them was new to the market and has a temporary number" in text
    assert "| AAA | 2005-02-01 | bought | +5.0% |" in text and "+0.0% (terms not found)" in text and "no record" in text
    text = make_page(ran, waiting=0, practice=True)
    assert "1 day on the check list has no answer" in make_page(ran, waiting=1, practice=False)
    assert "2 daily returns were put right by hand" in text and "practice on a year that was opened before" in text


def test_half_a_year_is_not_shown_as_a_yearly_rate():
    index = pd.bdate_range("2026-01-01", periods=120)
    row = report.total("x", pd.Series(0.0, index).where(index != index[3], 0.10), pd.Series(0.0, index))
    assert row["total"] == "+10.0%" and row["$10m became"] == "$11.00m"


@pytest.mark.parametrize("script", ["run_live", "run_live_backtest"])
def test_2026_does_not_run_by_accident(script, capsys, monkeypatch):
    module = __import__(script)
    monkeypatch.setattr("run_live.save", lambda *a: pytest.fail("something was written"))
    with pytest.raises(SystemExit):
        module.main(["--year", "2026"])
    assert "2026 has not been opened" in capsys.readouterr().err


def test_treasury_bill_rates_are_asked_for_up_to_the_open_day(tmp_path):
    asked = []

    class Db:
        def raw_sql(self, sql, date_cols=None):
            asked.append(sql)
            return pd.DataFrame({"date": pd.to_datetime(["2026-06-01"]), "rf": [0.003]})
    tbill.download(Db(), tmp_path, settings.LIVE_OPEN_UNTIL)
    assert f"and '{settings.LIVE_OPEN_UNTIL}'" in asked[0]
    assert (1 + tbill.load(pd.bdate_range("2026-06-01", "2026-06-30"), tmp_path)).prod() == pytest.approx(1.003)
