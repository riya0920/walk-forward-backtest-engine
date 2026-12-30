"""Task 11: monthly universe picker, on hand-made tables."""
from __future__ import annotations

import pandas as pd
import pytest

from engine.crsp.universe_picker import build_universe, save_universe

T = pd.Timestamp
DAYS = [T("2025-01-30"), T("2025-01-31"), T("2025-02-27"), T("2025-02-28"),
        T("2025-03-03"), T("2025-03-31")]

COMMON = {"sharetype": "NS", "securitytype": "EQTY", "securitysubtype": "COM",
          "usincflg": "Y", "issuertype": "CORP"}


def row(permno, permco, date, prc, shares, **kw):
    r = {"permno": permno, "permco": permco, "dlycaldt": date, "dlyprc": prc,
         "shrout": shares, "dlydelflg": "N", "day_missing": False, "frozen": False,
         **COMMON}
    r.update(kw)
    return r


def every_day(permno, permco, prc, shares, **kw):
    return [row(permno, permco, d, prc, shares, **kw) for d in DAYS]


def frame(*groups):
    return pd.DataFrame([r for g in groups for r in g])


def march(df, **kw):
    u = build_universe(df, months=["2025-03"], **kw)
    return u.set_index("permco")


def test_two_class_company_counted_once_with_sizes_added():
    df = frame(every_day(1, 10, 100.0, 10),      # class A: 1,000
               every_day(2, 10, 50.0, 30),       # class B: 1,500
               every_day(3, 20, 20.0, 100))      # one class: 2,000
    u = march(df)
    assert u.index.tolist() == [10, 20]           # 2,500 beats 2,000
    assert u.loc[10, "company_size"] == pytest.approx(2500.0)
    assert u.loc[10, "permno"] == 2               # its biggest class
    assert u.loc[10, "rank"] == 1 and u.loc[20, "rank"] == 2


def test_march_list_uses_only_data_up_to_end_of_february():
    base = frame(every_day(1, 10, 10.0, 100), every_day(2, 20, 20.0, 100))
    before = march(base)

    poisoned = base.copy()
    after = poisoned["dlycaldt"] > T("2025-02-28")
    poisoned.loc[after, "dlyprc"] = 1e9
    poisoned.loc[after, "shrout"] = 1
    extra = frame([row(9, 90, T("2025-03-03"), 1e6, 1e6)])   # huge newcomer in March
    pd.testing.assert_frame_equal(march(pd.concat([poisoned, extra])), before)


def test_size_is_from_the_last_trading_day_of_the_month_before():
    df = frame(every_day(1, 10, 10.0, 100), every_day(2, 20, 20.0, 100))
    df.loc[(df.permno == 1) & (df.dlycaldt == T("2025-02-27")), "dlyprc"] = 1000.0
    df.loc[(df.permno == 2) & (df.dlycaldt == T("2025-02-28")), "dlyprc"] = 50.0
    u = march(df)
    assert u.loc[20, "rank"] == 1                 # Feb 28 counts, Feb 27 does not
    assert u.loc[20, "company_size"] == pytest.approx(5000.0)


@pytest.mark.parametrize("bad", [
    {"sharetype": "AD"}, {"securitysubtype": "ETF"}, {"usincflg": "N"},
    {"issuertype": "REIT"}, {"dlyprc": float("nan")}, {"dlyprc": 0.0},
    {"day_missing": True}, {"frozen": True}, {"dlydelflg": "Y"}, {"shrout": 0},
])
def test_ineligible_class_is_left_out_and_not_added_to_its_company(bad):
    df = frame(every_day(1, 10, 100.0, 10), every_day(2, 10, 50.0, 30, **bad),
               every_day(3, 20, 20.0, 60))
    u = march(df)
    assert u.loc[10, "company_size"] == pytest.approx(1000.0)
    assert u.loc[10, "permno"] == 1
    assert u.loc[20, "rank"] == 1


def test_no_trade_day_bid_ask_price_counts_by_its_size():
    df = frame(every_day(1, 10, -40.0, 100))
    assert march(df).loc[10, "company_size"] == pytest.approx(4000.0)


def test_keeps_only_the_top_n_companies():
    df = frame(*[every_day(i, 100 + i, float(i), 100) for i in range(1, 6)])
    u = march(df, size=3)
    assert u.index.tolist() == [105, 104, 103]
    assert u["rank"].tolist() == [1, 2, 3]


def test_ties_go_to_the_lower_permco():
    df = frame(every_day(1, 30, 10.0, 100), every_day(2, 20, 10.0, 100))
    assert march(df).index.tolist() == [20, 30]


def test_saved_columns_and_month_label(tmp_path):
    df = frame(every_day(1, 10, 10.0, 100))
    u = build_universe(df)
    assert u.columns.tolist() == ["month", "permno", "permco", "company_size", "rank"]
    assert u["month"].tolist() == [T("2025-02-01"), T("2025-03-01")]
    paths = save_universe(u, data_dir=tmp_path)
    assert [p.name for p in paths] == ["universe_2025.parquet"]
    back = pd.read_parquet(paths[0])
    assert len(back) == 2 and back.columns.tolist() == u.columns.tolist()


def test_first_month_has_no_list():
    df = frame(every_day(1, 10, 10.0, 100))
    assert build_universe(df, months=["2025-01"]).empty
