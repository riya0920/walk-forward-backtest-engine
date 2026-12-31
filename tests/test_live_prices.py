"""The free 2026 prices, on small made-up tables. Nothing here goes online."""
from __future__ import annotations

import pandas as pd
import pytest

from engine.crsp import settings
from engine.live import prices as lp
from engine.live import sources

DAYS = pd.bdate_range("2025-01-01", periods=5)
START = "2024-12-31"


def closes(symbol, values, key="symbol"):
    return pd.DataFrame({key: symbol, "date": DAYS[:len(values)], "close": [float(v) for v in values]})


def bars(symbol, values):
    return closes(symbol, values).assign(open=1.0, volume=100)


def dividends(*rows):
    return pd.DataFrame(rows, columns=["symbol", "ex_date", "rate", "special"])


# ---- the date lock ----

def test_a_locked_day_is_never_asked_for(monkeypatch):
    monkeypatch.setattr(sources, "_get", lambda *a: pytest.fail("a locked day was asked for"))
    day_after = pd.Timestamp(settings.LIVE_OPEN_UNTIL) + pd.Timedelta(1, "D")
    for ask in (lambda: sources.bars(["AAA"], START, day_after, START),
                lambda: sources.events(START, day_after),
                lambda: sources.yahoo_returns(["AAA"], START, day_after)):
        with pytest.raises(sources.LockedError, match="locked"):
            ask()
    assert sources.check_open(settings.LIVE_OPEN_UNTIL) == settings.LIVE_OPEN_UNTIL


def test_every_page_is_read(monkeypatch):
    day = lambda d: {"t": f"2025-01-0{d}T05:00:00Z", "o": 1, "c": d, "v": 9}
    pages = {None: {"bars": {"AAA": [day(2)]}, "next_page_token": "more"},
             "more": {"bars": {"AAA": [day(3)]}, "next_page_token": None}}
    monkeypatch.setattr(sources, "_get", lambda url, q: pages[q.get("page_token")])
    got = sources.bars(["AAA"], "2025-01-01", "2025-01-31", START)
    assert got["close"].tolist() == [2, 3] and got["date"].iloc[1] == pd.Timestamp("2025-01-03")


def test_missing_keys_stop_the_run_without_showing_anything(monkeypatch):
    monkeypatch.delenv("APCA_TEST_ONLY_KEY", raising=False)
    with pytest.raises(RuntimeError, match="APCA_TEST_ONLY_KEY is not set"):
        sources._saved("APCA_TEST_ONLY_KEY")


# ---- which symbol is which stock ----

def test_a_share_class_is_found_by_its_price():
    stocks = pd.DataFrame({"permno": [1, 2, 3], "ticker": ["BRK", "HEI", "ZZZ"],
                           "securitynm": ["BERKSHIRE; COM B; CONS", "HEICO; COM A; CONS", "ZZZ; COM NONE; CONS"]})
    crsp = pd.concat([closes(1, [10, 11, 12], "permno"), closes(2, [20, 21, 22], "permno"),
                      closes(3, [5, 5, 5], "permno")])
    free = pd.concat([closes("BRK.B", [10, 11, 12]), closes("HEI", [30, 31, 32]),     # HEI: the other class
                      closes("HEI.A", [20, 21, 22]), closes("ZZZ", [9, 9, 9])])
    got = lp.match_symbols(stocks, crsp, lambda asked: free[free["symbol"].isin(asked)])
    assert got.set_index("permno")["symbol"].to_dict() == {1: "BRK.B", 2: "HEI.A"}


def test_a_few_equal_prices_are_not_enough():
    stocks = pd.DataFrame({"permno": [1], "ticker": ["AAA"], "securitynm": [""]})
    got = lp.match_symbols(stocks, closes(1, [10, 11, 12, 13], "permno"),
                           lambda asked: closes("AAA", [10, 11]))
    assert got.empty


def test_a_renamed_company_is_followed():
    changes = pd.DataFrame({"old_symbol": ["SQ", "OLD"], "new_symbol": ["XYZ", "NEW"],
                            "process_date": ["2025-01-03", "2024-01-01"]})
    got = lp.follow(["SQ", "OLD"], changes, START)
    assert got[got["asked"] == "SQ"]["symbol"].tolist() == ["SQ", "XYZ"]
    assert got[got["asked"] == "OLD"]["symbol"].tolist() == ["OLD"]      # that change was before the start


# ---- returns ----

def run(raw, adjusted, events, changes=None):
    history = lp.follow(sorted(set(raw["symbol"])), changes, START)
    return lp.daily_returns(raw, adjusted, events, history), history


def test_the_same_dividend_listed_twice_is_counted_once():
    events = {"cash_dividends": dividends(("AAA", "2025-01-02", 2.0, True), ("AAA", "2025-01-02", 2.0, True))}
    out, _ = run(bars("AAA", [100, 98, 98]), closes("AAA", [96, 98, 98]), events)
    assert out["ret_alpaca"].iloc[1] == pytest.approx(98 / 96 - 1)      # the wrong number is kept
    assert out["ret"].iloc[1] == pytest.approx(0.0)
    assert out["rebuilt"].tolist() == [False, True, False]
    assert pd.isna(out["ret"].iloc[0])


def test_a_dividend_paid_in_shares_is_not_also_cash():
    events = {"cash_dividends": dividends(("AAA", "2025-01-02", 1.05, False), ("AAA", "2025-01-02", 1.0, False)),
              "stock_dividends": pd.DataFrame({"symbol": ["AAA"], "ex_date": ["2025-01-02"], "rate": [1.05]})}
    out, _ = run(bars("AAA", [105, 99]), closes("AAA", [98, 99]), events)
    assert out["ret"].iloc[1] == pytest.approx((99 * 1.05 + 1.0) / 105 - 1)


def test_a_regular_and_a_special_dividend_of_the_same_size_go_to_a_person():
    events = {"cash_dividends": dividends(("F", "2025-01-02", 0.15, False), ("F", "2025-01-02", 0.15, True))}
    out, history = run(bars("F", [10, 9.7]), closes("F", [9.7, 9.7]), events)
    assert not out["rebuilt"].any() and out["ret"].iloc[1] == pytest.approx(0.0)
    unclear = lp.unclear_dividends(events, history)
    nothing = pd.DataFrame(columns=["symbol", "date", "ret"]).astype({"date": "datetime64[ns]", "ret": float})
    off, unchecked = lp.compare(out, nothing, unclear)
    assert off["why"].tolist() == [lp.UNCLEAR] and unchecked == ["F"]
    off, unchecked = lp.compare(out, out[["symbol", "date", "ret"]].dropna(), unclear)    # Yahoo confirms it
    assert off.empty and unchecked == []


def test_an_event_under_the_new_symbol_reaches_the_old_one():
    changes = pd.DataFrame({"old_symbol": ["SQ"], "new_symbol": ["XYZ"], "process_date": ["2025-01-02"]})
    events = {"cash_dividends": dividends(("XYZ", "2025-01-03", 2.0, False), ("XYZ", "2025-01-03", 2.0, False))}
    out, _ = run(bars("SQ", [100, 100, 98]), closes("SQ", [96, 96, 98]), events, changes)
    assert out["ret"].iloc[2] == pytest.approx(0.0)


# ---- Alpaca against Yahoo ----

def returns(symbol, values):
    return pd.DataFrame({"symbol": symbol, "date": pd.bdate_range("2025-01-01", periods=len(values)), "ret": values})


NO_DOUBT = pd.DataFrame({"asked": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]")})


def test_only_gaps_above_the_limit_are_listed():
    ours = returns("AAA", [0.0] * 20)
    theirs = returns("AAA", [0.0] * 18 + [0.009, 0.011])
    off, unchecked = lp.compare(ours, theirs, NO_DOUBT)
    assert off["ret_yahoo"].tolist() == [0.011] and off["why"].tolist() == [lp.DIFFERS] and unchecked == []


def test_a_symbol_yahoo_gave_to_another_company_is_not_compared():
    ours, theirs = returns("AAA", [0.0] * 20), returns("AAA", [0.05] * 20)
    off, unchecked = lp.compare(ours, theirs, NO_DOUBT)
    assert off.empty and unchecked == ["AAA"]


# ---- the check list ----

def listed(ret=0.05):
    return pd.DataFrame({"permno": [1, 2], "symbol": ["AAA", "BBB"], "date": DAYS[:2], "ret": [ret, 0.10],
                         "ret_yahoo": [0.01, 0.02], "gap": [abs(ret - 0.01), 0.08], "why": lp.DIFFERS})


def answer(path, permno, right, reason="company notice"):
    table = pd.read_csv(path, dtype={"right_pct": "string", "reason": "string"})
    table.loc[table["permno"] == permno, ["right_pct", "reason"]] = [right, reason]
    table.to_csv(path, index=False)


def test_an_answer_is_used_and_the_old_number_stays(tmp_path):
    path = tmp_path / "check_list.csv"
    prices = listed()[["permno", "symbol", "date", "ret"]].assign(ret_alpaca=[0.05, 0.10])
    checks = lp.check_list(listed(), lp.read_answers(path))
    lp.save_check_list(checks, path)
    assert lp.use_answers(prices, checks)[1] == 2                       # "not checked yet"

    answer(path, 1, "1.5")
    answer(path, 2, "OK")
    checks = lp.check_list(listed(), lp.read_answers(path))
    out, waiting = lp.use_answers(prices, checks)
    assert waiting == 0
    assert out["ret"].tolist() == pytest.approx([0.015, 0.10]) and out["ret_alpaca"].tolist() == [0.05, 0.10]
    assert checks.loc[0, ["alpaca_pct", "right_pct", "reason"]].tolist() == [5.0, "1.5", "company notice"]


def test_ok_is_asked_again_when_alpacas_number_changes(tmp_path):
    path = tmp_path / "check_list.csv"
    lp.save_check_list(lp.check_list(listed(), lp.read_answers(path)), path)
    answer(path, 1, "ok")
    assert lp.check_list(listed(ret=0.06), lp.read_answers(path))["right_pct"].isna().all()
    assert lp.check_list(listed(), lp.read_answers(path))["right_pct"].notna().sum() == 1


def test_an_answered_day_is_never_dropped(tmp_path):
    path = tmp_path / "check_list.csv"
    lp.save_check_list(lp.check_list(listed(), lp.read_answers(path)), path)
    answer(path, 1, "1.5")
    checks = lp.check_list(listed().iloc[1:], lp.read_answers(path))
    assert checks["permno"].tolist() == [1, 2]


@pytest.mark.parametrize("right, reason, message", [("maybe", "x", "must be a number"), ("1.5", None, "needs a reason")])
def test_a_bad_answer_stops_the_run(tmp_path, right, reason, message):
    path = tmp_path / "check_list.csv"
    lp.save_check_list(lp.check_list(listed(), lp.read_answers(path)), path)
    answer(path, 1, right, reason)
    with pytest.raises(ValueError, match=message):
        lp.read_answers(path)
