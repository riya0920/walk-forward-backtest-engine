"""The Treasury bill download and read, on a fake WRDS connection."""
from __future__ import annotations

import pandas as pd
import pytest

from engine.crsp import tbill

CALENDAR = pd.bdate_range("2025-01-01", "2025-02-28")


class FakeDb:
    def raw_sql(self, sql, date_cols=None):
        assert "ff.factors_monthly" in sql and "'2000-01-01' and '2025-12-31'" in sql
        return pd.DataFrame({"date": pd.to_datetime(["2025-01-01", "2025-02-01"]),
                             "rf": [0.0040, 0.0]})


def test_the_days_of_a_month_compound_back_to_its_rate(tmp_path):
    path = tbill.download(FakeDb(), tmp_path)
    assert path.exists() and not list(tmp_path.rglob("*.tmp"))
    rate = tbill.load(CALENDAR, tmp_path)
    assert rate.index.equals(CALENDAR)
    assert (1 + rate["2025-01"]).prod() - 1 == pytest.approx(0.0040)
    assert rate["2025-01"].nunique() == 1 and (rate["2025-02"] == 0).all()


def test_a_month_without_a_rate_stops_the_run(tmp_path):
    tbill.download(FakeDb(), tmp_path)
    with pytest.raises(ValueError, match="2025-03"):
        tbill.load(pd.bdate_range("2025-01-01", "2025-03-03"), tmp_path)
