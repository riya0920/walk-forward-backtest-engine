"""Companies that leave, and the free year behind the CRSP history. Made-up tables only."""
from __future__ import annotations

import pandas as pd
import pytest

from engine.crsp import settings
from engine.live import market as lm
from engine.live import prices as lp

DAYS = pd.bdate_range("2025-01-01", periods=8)
LAST, PAID = DAYS[3], DAYS[4]


def prices(**last_index):
    rows = [(k, s, d, 50.0) for k, (s, n) in enumerate(last_index.items(), 1) for d in DAYS[:n]]
    return pd.DataFrame(rows, columns=["permno", "symbol", "date", "close"])


def leave(events, buyer_close=lambda symbol, date: None, changes=None, **stocks):
    table = prices(**(stocks or {"AAA": 4, "STAYS": 8}))
    history = lp.follow(table["symbol"].unique(), changes, "2024-12-31")
    return lm.leavers(table, DAYS, events, history, buyer_close).set_index("symbol")


def cash_deal(symbol="AAA", rate=55.0, day=PAID, buyer="BUY"):
    return pd.DataFrame({"acquiree_symbol": [symbol], "effective_date": [day], "rate": [rate], "acquirer_symbol": [buyer]})


def test_a_cash_buyout_pays_the_deal_price_on_the_next_day():
    got = leave({"cash_mergers": pd.concat([cash_deal(), cash_deal(day=DAYS[6], buyer=None)])})     # listed twice
    assert list(got.index) == ["AAA"]
    r = got.loc["AAA"]
    assert (r["date"], r["last_day"], r["kind"], r["terms_found"]) == (PAID, LAST, lm.BOUGHT, True)
    assert r["return_used"] == pytest.approx(0.10)


def test_shares_are_valued_at_the_buyers_close_on_the_day_of_payment():
    deal = pd.DataFrame({"acquiree_symbol": ["AAA"], "effective_date": [DAYS[5]], "cash_rate": [20.0],
                         "acquiree_rate": [2.0], "acquirer_rate": [1.0], "acquirer_symbol": ["BUY"]})
    asked = []
    got = leave({"stock_and_cash_mergers": deal}, lambda s, d: asked.append((s, d)) or 90.0)
    assert asked == [("BUY", PAID)]
    assert got.loc["AAA", "return_used"] == pytest.approx((10.0 + 0.5 * 90.0) / 50.0 - 1)


def test_the_earlier_rules_are_used_without_terms():
    deal = pd.DataFrame({"acquiree_symbol": ["AAA"], "effective_date": [PAID], "acquiree_rate": [1.0],
                         "acquirer_rate": [1.0], "acquirer_symbol": ["BUY"]})
    got = leave({"stock_mergers": deal}).loc["AAA"]                      # the buyer's price is unknown
    assert got["return_used"] == settings.MISSING_DELIST_RETURN_MERGED and not got["terms_found"]
    removed = pd.DataFrame({"symbol": ["AAA"], "process_date": [DAYS[6]]})
    got = leave({"worthless_removals": removed}).loc["AAA"]
    assert (got["kind"], got["return_used"]) == (lm.REMOVED, settings.MISSING_DELIST_RETURN_DROPPED)


def test_a_deal_with_a_part_that_has_no_price_counts_as_not_found():
    deal = pd.DataFrame({"acquiree_symbol": ["AAA"], "effective_date": [PAID], "cash_rate": [49.0],
                         "acquiree_rate": [1.0], "acquirer_rate": [1.0], "acquirer_symbol": ["436CVR021"]})
    got = leave({"stock_and_cash_mergers": deal}).loc["AAA"]
    assert (got["return_used"], got["terms_found"], got["cash"]) == (settings.MISSING_DELIST_RETURN_MERGED, False, 49.0)


def test_nothing_is_guessed_when_no_reason_is_on_record():
    got = leave({"cash_mergers": pd.concat([cash_deal("OTHER"), cash_deal(day=pd.Timestamp("2025-06-01"))])})
    assert got.loc["AAA", "kind"] == lm.UNKNOWN and pd.isna(got.loc["AAA", "return_used"])


def test_a_deal_under_the_new_symbol_is_found():
    changes = pd.DataFrame({"old_symbol": ["AAA"], "new_symbol": ["NEW"], "process_date": [DAYS[1]]})
    got = leave({"cash_mergers": cash_deal("NEW")}, changes=changes)
    assert got.loc["AAA", "return_used"] == pytest.approx(0.10)


def test_free_prices_become_crsp_rows():
    before = pd.DataFrame({"permno": 1, "dlycaldt": pd.bdate_range(end="2024-12-31", periods=80), "dlyvol": 100.0,
                           "dlyret": [0.01, -0.01] * 40, "delisted": False})
    free = pd.DataFrame({"permno": 1, "date": DAYS[:3], "open": 1.0, "close": 2.0, "volume": 5, "ret": [0.0, 0.5, 0.01]})
    gone = pd.DataFrame({"permno": [1, 2], "date": [DAYS[3], DAYS[3]], "return_used": [0.1, None]})
    out = lm.as_crsp_rows(free, gone, before)
    assert out["jump_flag"].tolist() == [False, True, False, False]        # judged against CRSP's days
    assert out["delisted"].tolist() == [False, False, False, True]         # no row when nothing is known
    assert out["delist_return_used"].iloc[3] == 0.1 and out["dlycaldt"].iloc[3] == DAYS[3]
