"""The known patterns' download and read, on a fake WRDS connection."""
from __future__ import annotations

import pandas as pd
import pytest

from engine.crsp import factors

DAYS = pd.bdate_range("2017-01-02", "2017-01-06")


class FakeDb:
    def raw_sql(self, sql, date_cols=None):
        assert "ff.factors_daily" in sql and "'2000-01-01' and '2017-12-31'" in sql     # not 2018 on
        return pd.DataFrame({"date": DAYS, "mktrf": 0.01, "smb": 0.02, "hml": 0.03, "umd": 0.04})


def test_only_open_years_are_downloaded_and_the_names_are_plain(tmp_path):
    path = factors.download(FakeDb(), tmp_path)
    assert path.exists() and not list(tmp_path.rglob("*.tmp"))
    got = factors.load(DAYS, tmp_path)
    assert got.iloc[0].to_dict() == {"market": 0.01, "small": 0.02, "cheap": 0.03, "momentum": 0.04}


def test_a_missing_day_stops_the_run(tmp_path):
    factors.download(FakeDb(), tmp_path)
    with pytest.raises(ValueError, match="2017-01-09"):
        factors.load(pd.bdate_range("2017-01-02", "2017-01-09"), tmp_path)
