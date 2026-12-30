"""The two strategies and the walk-forward, on a small made-up market."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine import walkforward as wf
from engine.cross_section import Momentum, Past, Reversal
from engine.crsp import market as mk
from engine.crsp import settings

N = 30


def make(start="2000-12-01", end="2005-08-31", seed=0, garbage_from=None, members=None,
         dead=None, moves=None):
    """N stocks of random moves in CRSP's cleaned shape, all listed every month."""
    cal = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0004, 0.02, (len(cal), N))
    gap = rng.normal(0, 0.005, (len(cal), N))
    vol = rng.uniform(1e6, 2e6, (len(cal), N))
    for (day, k), r in (moves or {}).items():
        ret[cal.get_loc(day), k] = r
    if garbage_from is not None:
        late = cal >= garbage_from
        junk = np.random.default_rng(99)
        ret[late] = junk.uniform(-0.5, 0.9, (late.sum(), N))
        vol[late] = junk.uniform(1, 1e9, (late.sum(), N))
    close = 50 * np.cumprod(1 + ret, axis=0)
    rows = pd.DataFrame({
        "permno": np.tile(np.arange(1, N + 1), len(cal)), "dlycaldt": np.repeat(cal, N),
        "dlyprc": close.ravel(), "dlyopen": (close / (1 + ret) * np.exp(gap)).ravel(),
        "dlyret": ret.ravel(), "dlyvol": vol.ravel(), "day_missing": False,
        "jump_flag": np.abs(ret).ravel() > 0.3, "delisted": False, "delist_return_used": np.nan})
    for p, (day, r) in (dead or {}).items():
        rows = rows[(rows.permno != p) | (rows.dlycaldt <= day)]
        last = (rows.permno == p) & (rows.dlycaldt == day)
        rows.loc[last, ["delisted", "delist_return_used", "dlyprc", "dlyopen", "dlyret"]] = \
            [True, r, 0.0, np.nan, r]
    months = pd.period_range(cal[0], cal[-1], freq="M")[1:]
    lists = [(m.start_time, p) for m in months for p in range(1, N + 1)
             if members is None or members(m, p)]
    spy = pd.DataFrame({"open": 100.0, "close": 100.0, "ret": 0.0}, index=cal)
    return mk.build_market(rows, pd.DataFrame(lists, columns=["month", "permno"]), cal,
                           pd.Series(0.0001, index=cal), spy)


@pytest.fixture
def small(monkeypatch):
    """Short windows, so a few years are enough."""
    for k, v in dict(TRAIN_MONTHS=12, VALIDATE_MONTHS=6, SKIP_MONTHS=1, TEST_MONTHS=2,
                     FIRST_TRADE_MONTH="2002-01").items():
        monkeypatch.setattr(settings, k, v)


def day(past, date):
    return past.calendar.get_loc(date)


# ---- the strategies -----------------------------------------------------------------

def test_momentum_ranks_from_n_months_ago_to_one_month_ago():
    m = make()
    past = Past(m)
    i = day(past, "2002-06-28")                     # June's last trading day
    got = Momentum(3, names=5).target(past, i, ())
    rise = m.close.loc["2002-05-31"] / m.close.loc["2002-03-29"] - 1
    assert set(got) == set(rise.nlargest(5).index)
    assert set(got.values()) == {0.2}


def test_momentum_ignores_the_latest_month():
    jump = {("2002-06-14", 0): 5.0}                 # stock 1 goes up sixfold in June
    a = Momentum(3, names=5).target(p := Past(make()), day(p, "2002-06-28"), ())
    b = Momentum(3, names=5).target(p := Past(make(moves=jump)), day(p, "2002-06-28"), ())
    assert set(a) == set(b)


def test_reversal_buys_what_fell_and_shorts_what_rose():
    m = make()
    past = Past(m)
    i = day(past, "2002-06-14")
    got = Reversal(5, names=5).target(past, i, ())
    rise = m.close.iloc[i] / m.close.iloc[i - 5] - 1
    assert {t for t, w in got.items() if w > 0} == set(rise.nsmallest(5).index)
    assert {t for t, w in got.items() if w < 0} == set(rise.nlargest(5).index)
    assert sum(w for w in got.values() if w > 0) == pytest.approx(0.5)
    assert sum(got.values()) == pytest.approx(0.0)


def test_trade_days_and_the_list_used():
    past = Past(make())
    end, mid = day(past, "2002-06-28"), day(past, "2002-06-14")
    assert past.is_month_end(end) and not past.is_month_end(mid)
    assert past.is_week_end(mid) and not past.is_week_end(day(past, "2002-06-13"))
    # decided on June's last day, traded in July: July's list
    assert str(past.trade_month(end)) == "2002-07" and str(past.trade_month(mid)) == "2002-06"


def test_only_listed_living_stocks_are_picked():
    m = make(members=lambda month, p: p <= 20, dead={7: ("2002-06-10", -1.0)})
    past = Past(m)
    got = Reversal(5, names=9).target(past, day(past, "2002-06-14"), ())
    assert max(got) <= 20 and 7 not in got


def test_waiting_keeps_a_stock_three_months_then_lets_go():
    gone = pd.period_range("2002-07", "2003-12", freq="M")
    past = Past(make(members=lambda month, p: not (p == 4 and month in gone)))
    held_after = {}
    for date in ("2002-06-28", "2002-07-31", "2002-08-30", "2002-09-30"):
        i = day(past, date)
        held_after[date] = (4 in Momentum(3, 3, names=5).target(past, i, (4,)),
                            4 in Momentum(3, 0, names=5).target(past, i, (4,)))
    # off the list from July: kept for July, August and September, sold for October
    assert [w for w, _ in held_after.values()] == [True, True, True, False]
    assert not any(now for _, now in held_after.values())
    # the waiting stock uses one of the places; it does not add one
    assert len(Momentum(3, 3, names=5).target(past, day(past, "2002-06-28"), (4,))) == 5


# ---- the walk-forward -----------------------------------------------------------------

def test_the_agreed_windows():
    w = wf.windows("2025-12")
    assert len(w) == 125 and len(wf.windows("2017-12")) == 77
    show = lambda s: f"{s[0]}..{s[1]}"
    assert [show(w[0].train), show(w[0].validate), show(w[0].test)] == \
        ["2001-02..2004-01", "2004-02..2005-01", "2005-03..2005-04"]
    months = [m for x in w for m in pd.period_range(*x.test, freq="M")]
    assert len(months) == len(set(months)) == 250        # no month tested twice


def versions():
    return [Reversal(d, names=5) for d in (5, 10, 21)]


def test_the_winner_comes_from_training_then_validation(small):
    m = make()
    res = wf.walk_forward(m, versions())
    row, w = res.choices.iloc[0], wf.windows("2005-08")[0]
    s = lambda k, span: wf.sharpe(wf.in_months(res.version_returns[k], span), m.cash_rate)
    top2 = sorted(res.version_returns, key=lambda k: s(k, w.train), reverse=True)[:2]
    assert row.finalists == ", ".join(top2)
    assert row.chosen == max(top2, key=lambda k: s(k, w.validate))


def test_the_result_is_one_account_over_the_test_months_only(small):
    res = wf.walk_forward(make(), versions())
    days = res.test.returns.index
    assert str(days[0].to_period("M")) == res.choices.test_from.iloc[0]
    assert str(days[-1].to_period("M")) == res.choices.test_to.iloc[-1]
    assert (1 + res.test.returns).prod() == pytest.approx(res.test.equity.iloc[-1])


def test_nothing_before_a_date_changes_when_the_future_is_garbage(small):
    cut = pd.Timestamp("2004-10-15")
    for vs in (versions(), [Momentum(k, w, names=5) for k, w in ((3, 3), (6, 3), (9, 3))]):
        a, b = (wf.walk_forward(make(garbage_from=g), vs) for g in (None, cut))
        x, y = a.test.returns[:cut - pd.Timedelta(days=1)], b.test.returns[:cut - pd.Timedelta(days=1)]
        assert len(x) > 100
        pd.testing.assert_series_equal(x, y)
        assert not a.test.returns.equals(b.test.returns)          # the garbage was used later


def test_the_garbage_test_catches_a_strategy_that_peeks(small):
    class Peeks(Reversal):
        def target(self, past, i, held):
            return super().target(past, min(i + 5, len(past.calendar) - 1), held)
    cut = pd.Timestamp("2004-10-15")
    a, b = (wf.walk_forward(make(garbage_from=g), [Peeks(5, names=5), Peeks(10, names=5)])
            for g in (None, cut))
    end = cut - pd.Timedelta(days=1)
    assert not a.test.returns[:end].equals(b.test.returns[:end])


def test_the_jump_check_makes_the_same_trades(small):
    res = wf.walk_forward(make(moves={("2004-03-10", k): 0.6 for k in range(N)}), versions())
    assert res.test.n_rebalances == res.test_no_jumps.n_rebalances
    flat = res.test_no_jumps.returns["2004-03-10"]
    assert abs(flat) < 1e-3 < abs(res.test.returns["2004-03-10"])


# ---- the lock on 2018-2025 --------------------------------------------------------------

def test_locked_years_are_not_read(monkeypatch, tmp_path):
    read = []
    days = pd.bdate_range("2017-12-01", "2018-01-31")
    def fake_clean(store, years, columns=None, permnos=None):
        read.extend(years)
        d = days[days.year <= max(years)]
        return pd.concat([pd.DataFrame({
            "permno": p, "dlycaldt": d, "dlyopen": 1.0, "dlyprc": 1.0, "dlyret": 0.0, "dlyvol": 1.0,
            "day_missing": False, "jump_flag": False, "delisted": False,
            "delist_return_used": np.nan}) for p in permnos], ignore_index=True)
    folder = mk.store_path(mk.years_in_window(), tmp_path) / "universe"
    folder.mkdir(parents=True)
    for y in mk.years_in_window():
        pd.DataFrame({"month": [pd.Timestamp(y, 6, 1)], "permno": [1]}).to_parquet(folder / f"universe_{y}.parquet")
    monkeypatch.setattr(mk, "load_clean", fake_clean)
    monkeypatch.setattr(mk, "stored_calendar", lambda store, years: days)
    monkeypatch.setattr(mk.tbill, "load", lambda cal, data_dir: pd.Series(0.0, index=cal))
    m = mk.load_market(data_dir=tmp_path)
    assert max(read) == 2017 and m.calendar.max().year == 2017 and max(m.lists).year == 2017
    read.clear()
    assert mk.load_market(final_exam=True, data_dir=tmp_path).calendar.max().year == 2018
    assert max(read) == 2025


def test_a_later_start_is_a_fresh_account_with_the_same_choices(small):
    m = make()
    whole = wf.walk_forward(m, versions())
    late = wf.walk_forward(m, versions(), first_test="2004-02")
    assert late.choices.test_from.iloc[0] == "2004-02"
    same = whole.choices[whole.choices.test_from >= "2004-02"].reset_index(drop=True)
    pd.testing.assert_frame_equal(late.choices, same)
    # a new account: its value is only what these months made, after buying everything again
    assert (1 + late.test.returns).prod() == pytest.approx(late.test.equity.iloc[-1])
    assert late.test.returns.index[0] == m.calendar[m.calendar >= "2004-02-01"][0]
    assert len(late.test.returns) < len(whole.test.returns)


def test_the_final_exam_runs_only_once(monkeypatch, tmp_path):
    import run_crsp_backtest as run
    monkeypatch.setattr(run, "DOCS", tmp_path)
    monkeypatch.setattr(run, "load_market", lambda **kw: pytest.fail("data was read"))
    (tmp_path / "CRSP_FINAL_EXAM.md").write_text("done")
    for args in (["--final-exam"], ["--rehearse", "2018"], ["--final-exam", "--rehearse", "2014"]):
        with pytest.raises(SystemExit):
            run.main(args)
