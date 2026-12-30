"""Task 10: the gatekeeper, on hand-made tables."""
from __future__ import annotations

import pandas as pd
import pytest

from engine.crsp.checks import DuplicateKeyError
from engine.crsp.gatekeeper import Gatekeeper
from engine.data import LookAheadError

D = pd.bdate_range("2025-01-06", periods=5)        # Mon .. Fri


def data():
    rows = []
    for permno, base, old, new in ((1, 10.0, "FB", "META"), (2, 50.0, "XYZ", "XYZ")):
        for i, d in enumerate(D):
            rows.append({"permno": permno, "dlycaldt": d,
                         "dlyopen": base + i + 0.5, "dlyprc": base + i,
                         "ticker": old if i < 3 else new, "siccd": 7370 if i >= 3 else 3571})
    df = pd.DataFrame(rows)
    df.loc[(df.permno == 2) & (df.dlycaldt == D[1]), "dlyprc"] = -51.0   # no-trade day
    return df


def test_history_is_a_copy_that_cannot_change_the_data():
    gk = Gatekeeper(data(), today=D[2])
    h = gk.history()
    h.loc[:, "dlyprc"] = -999.0
    h.drop(h.index, inplace=True)
    again = gk.history()
    assert len(again) == 6 and (again.dlyprc != -999.0).all()


def test_changing_the_input_frame_does_not_change_the_gatekeeper():
    df = data()
    gk = Gatekeeper(df, today=D[4])
    df.loc[:, "dlyprc"] = 0.0
    assert (gk.history().dlyprc != 0.0).all()


def test_every_handout_is_a_copy():
    gk = Gatekeeper(data(), today=D[2])
    gk.on().loc[:, "dlyprc"] = 0.0
    gk.close().loc[:] = 0.0
    gk.open().loc[:] = 0.0
    gk.names().loc[:, "ticker"] = "HACK"
    assert gk.close().tolist() == [12.0, 52.0]
    assert gk.open().tolist() == [12.5, 52.5]
    assert gk.names().ticker.tolist() == ["FB", "XYZ"]


@pytest.mark.parametrize("ask", [
    lambda gk: gk.history(end=D[3]),
    lambda gk: gk.on(D[3]),
    lambda gk: gk.close(D[3]),
    lambda gk: gk.open(D[3]),
    lambda gk: gk.names(D[3]),
])
def test_a_date_after_today_raises(ask):
    gk = Gatekeeper(data(), today=D[2])
    with pytest.raises(LookAheadError):
        ask(gk)


def test_history_stops_at_today():
    gk = Gatekeeper(data(), today=D[2])
    assert gk.history().dlycaldt.max() == D[2]
    assert gk.history(start=D[1]).dlycaldt.unique().tolist() == [D[1], D[2]]
    assert list(gk.calendar_so_far) == list(D[:3])


def test_tomorrows_open_is_not_visible_today_only_after_advancing():
    gk = Gatekeeper(data(), today=D[2])
    with pytest.raises(LookAheadError):
        gk.open(D[3])
    assert D[3] not in gk.history().dlycaldt.tolist()
    decision_close = gk.close()                     # decide at today's close
    assert gk.advance() == D[3]
    fill = gk.open()                                # trade at tomorrow's open
    assert fill.tolist() == [13.5, 53.5]
    assert decision_close.tolist() == [12.0, 52.0]


def test_close_uses_the_size_of_a_no_trade_price():
    gk = Gatekeeper(data(), today=D[1])
    assert gk.close().loc[2] == 51.0


def test_names_and_industry_are_as_of_the_date():
    gk = Gatekeeper(data(), today=D[4])
    assert gk.names(D[2]).loc[1, "ticker"] == "FB"
    assert gk.names(D[2]).loc[1, "siccd"] == 3571
    assert gk.names().loc[1, "ticker"] == "META"
    assert gk.names().loc[1, "siccd"] == 7370


def test_clock_only_moves_forward_and_stops_at_the_end():
    gk = Gatekeeper(data(), today=D[3])
    with pytest.raises(ValueError):
        gk.move_to(D[1])
    gk.advance()
    with pytest.raises(LookAheadError):
        gk.advance()


def test_move_to_a_holiday_lands_on_the_last_trading_day_before_it():
    gk = Gatekeeper(data())
    assert gk.move_to(pd.Timestamp("2025-01-12")) == D[4]     # a Sunday


def test_refuses_data_with_repeated_rows():
    with pytest.raises(DuplicateKeyError):
        Gatekeeper(pd.concat([data(), data()]))
