"""Task 9: names and tickers as of each date, on hand-made tables."""
from __future__ import annotations

import pandas as pd
import pytest

from engine.crsp.checks import DuplicateKeyError
from engine.crsp.names import attach_names

D = pd.bdate_range("2025-01-02", periods=10)
T = pd.Timestamp


def daily(permno=1, days=D):
    return pd.DataFrame({"permno": permno, "permco": 500 + permno, "dlycaldt": days,
                         "dlyprc": 10.0})


def span(permno, start, end, ticker, name, siccd=3571):
    return {"permno": permno, "permco": 999, "secinfostartdt": T(start),
            "secinfoenddt": T(end), "ticker": ticker, "issuernm": name,
            "securitynm": name + " COM", "primaryexch": "Q", "siccd": siccd,
            "sharetype": "NS", "securitytype": "EQTY", "securitysubtype": "COM",
            "usincflg": "Y", "issuertype": "CORP"}


def names(*rows):
    return pd.DataFrame(list(rows))


RENAMED = names(span(1, "2020-01-01", "2025-01-08", "FB", "FACEBOOK INC"),
                span(1, "2025-01-09", "2025-12-31", "META", "META PLATFORMS INC", 7370))


def test_ticker_change_is_one_continuous_permno_history():
    out = attach_names(daily(), RENAMED)
    assert len(out) == len(D) and out.permno.unique().tolist() == [1]
    assert out.dlycaldt.tolist() == list(D)              # no break, no repeat
    assert out.ticker.tolist() == ["FB"] * 5 + ["META"] * 5
    assert out.siccd.tolist() == [3571] * 5 + [7370] * 5


def test_name_is_the_one_in_force_on_the_date_not_the_latest():
    out = attach_names(daily(), RENAMED)
    assert out.loc[out.dlycaldt == T("2025-01-08"), "issuernm"].item() == "FACEBOOK INC"
    assert out.loc[out.dlycaldt == T("2025-01-09"), "issuernm"].item() == "META PLATFORMS INC"


def test_a_date_with_no_name_in_force_gets_none_not_a_later_one():
    late = names(span(1, "2025-01-09", "2025-12-31", "META", "META PLATFORMS INC"))
    out = attach_names(daily(), late)
    assert out.name_found.tolist() == [False] * 5 + [True] * 5
    assert out.ticker.iloc[:5].isna().all()


def test_a_name_that_has_ended_is_not_carried_forward():
    ended = names(span(1, "2020-01-01", "2025-01-03", "OLD", "OLD CO"))
    out = attach_names(daily(), ended)
    assert out.name_found.tolist() == [True, True] + [False] * 8


def test_reused_ticker_never_joins_two_stocks():
    two = names(span(1, "2020-01-01", "2025-01-08", "ABC", "FIRST CO"),
                span(2, "2025-01-09", "2025-12-31", "ABC", "SECOND CO"))
    out = attach_names(pd.concat([daily(1), daily(2)]), two)
    first = out[out.permno == 1]
    assert first.issuernm.dropna().unique().tolist() == ["FIRST CO"]
    assert out[out.permno == 2].issuernm.dropna().unique().tolist() == ["SECOND CO"]


def test_join_check_fails_on_overlapping_name_rows():
    overlap = names(span(1, "2020-01-01", "2025-01-10", "FB", "FACEBOOK INC"),
                    span(1, "2025-01-09", "2025-12-31", "META", "META PLATFORMS INC"))
    with pytest.raises(DuplicateKeyError, match="two names"):
        attach_names(daily(), overlap)


def test_join_check_fails_on_repeated_daily_rows():
    with pytest.raises(DuplicateKeyError, match="names join"):
        attach_names(pd.concat([daily(), daily()]), RENAMED)


def test_originals_unchanged_and_daily_permco_kept():
    d = daily()
    out = attach_names(d, RENAMED)
    pd.testing.assert_frame_equal(out[d.columns], d)
    assert (out.permco == 501).all()
