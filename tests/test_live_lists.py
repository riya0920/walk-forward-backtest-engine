"""The monthly list from free data, on small made-up tables. Nothing here goes online."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from engine.crsp import settings
from engine.live import ids, lists, sec
from engine.live.sources import LockedError

T = pd.Timestamp


# ---- SEC numbers ----

def company(*rows):
    out = pd.DataFrame(rows, columns=["tic", "cusip", "cik", "fic", "sic", "exchg"])
    return out.assign(security=out["cik"].astype(str), tpci="0", dldtei=None, conm=out["tic"] + " INC")


CRSP = pd.DataFrame({"permno": [1, 2, 3], "permco": [1, 2, 3], "cusip9": ["11111111A", "22222222A", "33333333A"],
                     "hdrcusip9": ["11111111A", "99999999A", "33333333A"]})
KNOWN = pd.DataFrame({"permno": [1, 2, 3], "symbol": ["AAA", "BBB", "CCC"]})


def test_a_stock_is_linked_by_cusip_and_only_then_by_symbol():
    c = company(("OTHER", "111111119", 10, "USA", "1", 11),       # AAA under another symbol today
                ("AAA", "777777777", 66, "USA", "1", 11),         # another company uses AAA today
                ("GONE", "999999999", 20, "USA", "1", 11),        # BBB, by the CUSIP it had last
                ("CCC", "888888888", 30, "USA", "1", 11))         # CCC, whose CUSIP has changed
    got = ids.link(CRSP, c, KNOWN)
    assert got.set_index("permno")["cik"].to_dict() == {1: 10, 2: 20, 3: 30}


def test_a_second_share_class_takes_its_companys_number():
    crsp = CRSP.assign(permco=[1, 2, 1])
    got = ids.link(crsp, company(("AAA", "111111119", 10, "USA", "1", 11)), KNOWN)
    assert got.set_index("permno")["cik"].to_dict() == {1: 10, 3: 10}


def test_only_unknown_us_shares_may_be_new():
    c = company(("NEW", "1", 50, "USA", "1", 14), ("AAA", "2", 51, "USA", "1", 14), ("OLD", "111111119", 10, "USA", "1", 14),
                ("HEIR", "8", 10, "USA", "1", 14),                # new shares, an old company's SEC number
                ("FOREIGN", "4", 52, "IRL", "1", 14), ("TRUST", "5", 53, "USA", ids.REAL_ESTATE_TRUST, 14),
                ("OTC", "6", 54, "USA", "1", 19), ("GONE.2", "7", 55, "USA", "1", 14))
    got = ids.maybe_new(c, CRSP, ["AAA"], "2024-12-31")
    assert got["tic"].tolist() == ["NEW", "HEIR"]


def test_a_temporary_number_never_changes():
    found = lambda *r: pd.DataFrame(r, columns=["symbol", "cik", "name", "first_day"]).assign(
        security=lambda d: d["cik"].astype(str))
    one = lists.number_new_companies(found(("BBB", 5, "B", T("2025-03-01")), ("AAA", 4, "A", T("2025-06-01"))))
    first = settings.FIRST_TEMPORARY_NUMBER
    assert one["permno"].tolist() == [first, first + 1] and one["symbol"].tolist() == ["BBB", "AAA"]
    two = lists.number_new_companies(found(("BBB", 5, "B", T("2025-03-01")), ("AAA", 4, "A", T("2025-06-01")),
                                           ("EARLY", 6, "E", T("2025-02-01"))), one)
    assert two.set_index("symbol")["permno"].to_dict() == {"BBB": first, "AAA": first + 1, "EARLY": first + 2}
    assert two["permno_crsp"].isna().all()
    renamed = lists.number_new_companies(found(("ZZZ", 5, "B", T("2025-03-01"))), two)
    assert renamed.set_index("symbol")["permno"]["ZZZ"] == first and len(renamed) == 3


def test_the_real_number_is_found_later():
    new = pd.DataFrame({"permno": [900001, 900002], "security": ["10", "20"]})
    c = company(("ANY", "111111119", 10, "USA", "1", 11), ("NOT", "555555555", 20, "USA", "1", 11))
    got = ids.crsp_numbers(new, c, CRSP)
    assert got[900001] == 1 and pd.isna(got[900002])


def test_temporary_numbers_cannot_meet_crsp_numbers():
    assert settings.FIRST_TEMPORARY_NUMBER > 99_999         # CRSP's have five digits


# ---- reading the SEC ----

COVER = b"""<x:xbrl xmlns:x="http://x" xmlns:dei="http://dei" xmlns:d="http://d">
  <x:context id="a"><x:entity><x:segment><d:explicitMember dimension="c">us-gaap:CommonClassAMember</d:explicitMember>
    </x:segment></x:entity><x:period><x:instant>2025-04-18</x:instant></x:period></x:context>
  <x:context id="b"><x:entity><x:segment><d:explicitMember dimension="c">us-gaap:CommonClassBMember</d:explicitMember>
    </x:segment></x:entity><x:period><x:instant>2025-04-18</x:instant></x:period></x:context>
  <dei:TradingSymbol contextRef="a">meta</dei:TradingSymbol>
  <dei:EntityCommonStockSharesOutstanding contextRef="a">2180</dei:EntityCommonStockSharesOutstanding>
  <dei:EntityCommonStockSharesOutstanding contextRef="b">340</dei:EntityCommonStockSharesOutstanding>
</x:xbrl>"""


def test_the_cover_page_gives_each_class():
    assert sec.read_report(COVER) == [("2025-04-18", "CommonClassAMember", "META", 2180.0),
                                      ("2025-04-18", "CommonClassBMember", "", 340.0)]


def test_only_reports_filed_in_the_period_are_used(monkeypatch):
    row = lambda filed, form: {"filed": filed, "end": "2025-01-15", "form": form, "val": 5}
    page = {"units": {"shares": [row("2024-01-01", "10-K"), row("2025-02-01", "10-K"), row("2025-02-02", "8-K"),
                                 row("2025-09-01", "10-Q")]}}
    monkeypatch.setattr(sec, "_get", lambda url: json.dumps(page).encode())
    assert sec.counts([7], "2025-01-01", "2025-06-30")["filed"].tolist() == [T("2025-02-01")]


def test_reports_of_a_company_with_many_filings_are_found(monkeypatch):
    table = lambda filed: {"form": ["10-Q"], "filingDate": [filed], "accessionNumber": ["0-1-" + filed],
                           "primaryDocument": ["q.htm"]}
    first = {"filings": {"recent": table("2025-05-01"),
                         "files": [{"name": "older.json", "filingFrom": "2025-01-01", "filingTo": "2025-04-30"}]}}
    pages = {"older.json": table("2025-02-01")}
    monkeypatch.setattr(sec, "_get", lambda url: json.dumps(pages.get(url.rsplit("/", 1)[-1], first)).encode())
    assert [f[0] for f in sec._filings(1, "2025-01-01", "2025-06-30")] == ["2025-02-01", "2025-05-01"]


def test_the_sec_code_keeps_the_lock_and_the_address_to_itself(monkeypatch):
    monkeypatch.setattr(sec, "_saved", lambda name: pytest.fail("the address was read"))
    with pytest.raises(ValueError, match="not an SEC address"):
        sec._get("https://example.com/")
    late = T(settings.LIVE_OPEN_UNTIL) + pd.Timedelta(1, "D")
    for ask in (sec.counts, sec.reports):
        with pytest.raises(LockedError):
            ask([1], "2026-01-01", late)


# ---- which class, and how many shares ----

def cover(*rows):
    return pd.DataFrame(rows, columns=["member", "symbol", "shares"])


def stock(symbol="AAA", securitynm="", shares=float("nan")):
    return SimpleNamespace(symbol=symbol, securitynm=securitynm, shares=shares)


TWO = cover(("CommonClassAMember", "", 100.0), ("CommonClassBMember", "", 900.0))


@pytest.mark.parametrize("wanted, page, member", [
    (stock(shares=905.0), TWO, "CommonClassBMember"),                               # CRSP's count confirms it
    (stock("BRK.B"), cover(("X", "BRK.A", 1.0), ("Y", "BRK.B", 2.0)), "Y"),         # trading symbol
    (stock(securitynm="A CO; COM B; CONS"), TWO, "CommonClassBMember"),             # class letter
    (stock(), cover(("CommonStockMember", "", 5.0), ("CommonClassBMember", "", 9.0)), "CommonStockMember"),
    (stock(securitynm=pd.NA), TWO, "CommonClassAMember"),                           # a new company
    (stock(), cover(("P", "", 5.0), ("Q", "", 9.0)), None),                          # nothing says which
])
def test_the_class_is_chosen_in_the_agreed_order(wanted, page, member):
    assert lists.choose_class(wanted, page) == member


def test_a_class_confirmed_by_crsp_is_kept_in_later_reports():
    stocks = pd.DataFrame({"permno": [1], "symbol": ["AAA"], "securitynm": [""], "shares": [900.0]})
    links = pd.DataFrame({"permno": [1], "cik": [7]})
    page = lambda filed, a, b: pd.DataFrame({"cik": 7, "filed": T(filed), "counted": T(filed), "symbol": "",
                                             "member": ["CommonClassAMember", "CommonClassBMember"], "shares": [a, b]})
    full = pd.concat([page("2024-11-01", 100.0, 900.0), page("2025-02-01", 100.0, 2000.0)])
    got = lists.stock_counts(stocks, links, pd.DataFrame(columns=sec.COLUMNS), full, "2024-12-31")
    assert got["shares"].tolist() == [900.0, 2000.0]


def test_a_new_companys_count_from_before_it_traded_is_left_out():
    stocks = pd.DataFrame({"permno": [900001, 1], "symbol": ["NEW", "OLD"], "securitynm": [pd.NA, ""],
                           "shares": [float("nan"), 10.0], "first_day": [T("2025-08-07"), pd.NaT]})
    links = pd.DataFrame({"permno": [900001, 1], "cik": [7, 8]})
    row = lambda cik, day, n: (cik, T(day), T(day), "", "", n)
    quick = pd.DataFrame([row(7, "2025-05-14", 1000.0), row(7, "2025-11-10", 1e9), row(8, "2025-05-14", 10.0)],
                         columns=sec.COLUMNS)
    got = lists.stock_counts(stocks, links, quick, pd.DataFrame(columns=sec.COLUMNS), "2024-12-31")
    assert got.groupby("permno")["shares"].agg(list).to_dict() == {1: [10.0], 900001: [1e9]}


NO_SPLIT = pd.DataFrame({"permno": pd.Series(dtype=int), "date": pd.Series(dtype="datetime64[ns]"),
                         "value": pd.Series(dtype=float)})


def test_a_report_is_not_used_before_it_is_filed():
    counts = pd.DataFrame({"permno": [1, 1], "filed": [T("2025-02-01"), T("2025-05-02")],
                           "counted": [T("2025-01-15"), T("2025-04-18")], "shares": [100.0, 120.0]})
    assert lists.shares_on("2025-04-30", counts, NO_SPLIT)[1] == 100.0      # counted by then, but not out yet
    assert lists.shares_on("2025-05-30", counts, NO_SPLIT)[1] == 120.0
    assert lists.shares_on("2025-01-31", counts, NO_SPLIT).empty


def test_a_split_after_the_count_is_added():
    counts = pd.DataFrame({"permno": [1], "filed": [T("2025-10-20")], "counted": [T("2025-10-15")], "shares": [100.0]})
    split = pd.DataFrame({"permno": [1, 1, 1], "date": pd.to_datetime(["2025-06-01", "2025-11-17", "2025-12-10"]),
                          "value": [3.0, 10.0, 2.0]})
    assert lists.shares_on("2025-10-31", counts, split)[1] == 100.0
    assert lists.shares_on("2025-11-28", counts, split)[1] == 1000.0        # not the June or December one


def test_a_typo_is_left_out_and_the_last_good_count_stays():
    row = lambda p, filed, n: {"permno": p, "filed": T(filed), "counted": T(filed), "shares": n}
    counts = pd.DataFrame([row(1, "2024-11-01", 81e12), row(1, "2025-02-01", 82e6), row(1, "2025-05-01", 82e9),
                           row(2, "2025-02-01", 150e6), row(2, "2025-08-01", 2800e6),       # real: a merger
                           row(3, "2025-02-01", 5e6),                                       # real: a 1-for-200 split
                           row(4, "2025-05-01", 7e6)])                                      # new, nothing to compare with
    split = pd.DataFrame({"permno": [3], "date": [T("2025-01-15")], "value": [1 / 200]})
    good, bad = lists.drop_typos(counts, pd.Series({1: 80e6, 2: 150e6, 3: 1000e6}), split, "2024-12-31")
    assert bad["shares"].tolist() == [81e12, 82e9]
    assert good["shares"].tolist() == [82e6, 150e6, 2800e6, 5e6, 7e6]


def test_old_counts_are_noticed():
    ends = pd.to_datetime(["2025-01-31", "2025-06-30"])
    assert lists.has_gap(pd.Series(pd.to_datetime(["2024-11-01"])), ends)
    assert not lists.has_gap(pd.Series(pd.to_datetime(["2024-11-01", "2025-05-01"])), ends)
    assert lists.has_gap(pd.Series(dtype="datetime64[ns]"), ends)


# ---- the list ----

def test_classes_are_added_up_and_the_biggest_one_stands_for_the_company():
    close = pd.Series({1: 10.0, 2: 10.0, 3: 10.0, 4: 10.0, 5: float("nan")})
    shares = pd.Series({1: 40.0, 2: 45.0, 3: 80.0, 4: 1.0, 5: 999.0})
    company_of = pd.Series({1: 7, 2: 7, 3: 8, 4: 9, 5: 10})
    got = lists.make_list("2025-01-31", close, shares, company_of, size=2)
    assert got["permno"].tolist() == [2, 3] and got["permco"].tolist() == [7, 8]    # 85 against 80
    assert got["company_size"].tolist() == pytest.approx([0.85, 0.80]) and got["rank"].tolist() == [1, 2]
    assert (got["month"] == T("2025-02-01")).all()


# ---- saved downloads ----

def test_a_saved_download_is_used_only_for_the_same_question(tmp_path):
    import run_live
    path, made = tmp_path / "x.pkl", []
    ask = lambda asked, again=False: run_live.kept(path, again, asked, lambda: made.append(asked) or len(made))
    run_live.save(path, (pd.DataFrame({"a": [1]}), 2))      # a file from before questions were kept
    assert ask("one") == 1 and ask("one") == 1
    assert ask("two") == 2 and ask("two", again=True) == 3
