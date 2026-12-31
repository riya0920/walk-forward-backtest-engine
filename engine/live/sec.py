"""Share counts from the companies' own reports to the SEC, each with the day it was filed.

  1. counts    the quick lookup: one number per report, for companies with one share class
  2. reports   for the others, the cover page of the report itself: one number per class

The SEC asks automated visitors for a contact address. It is read from the environment
variable SEC_CONTACT_EMAIL, is sent to the SEC only, and is never written in this repo.
"""
from __future__ import annotations

import gzip
import json
import re
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .sources import TRIES, _saved, check_open

COUNT = "EntityCommonStockSharesOutstanding"
CONCEPT_URL = "https://data.sec.gov/api/xbrl/companyconcept/CIK{:010d}/dei/" + COUNT + ".json"
FILINGS_URL = "https://data.sec.gov/submissions/{}"
REPORT_URL = "https://www.sec.gov/Archives/edgar/data/{}/{}/{}"
SEC_HOSTS = ("https://data.sec.gov/", "https://www.sec.gov/")
FORMS = ("10-K", "10-Q", "10-KT", "10-QT")
A_SECOND = 8                    # requests; the SEC allows 10
AT_ONCE = 4
COLUMNS = ["cik", "filed", "counted", "member", "symbol", "shares"]

_turn, _next = threading.Lock(), [0.0]


def _get(url: str) -> bytes | None:
    """One SEC page, or None if it does not exist."""
    if not url.startswith(SEC_HOSTS):
        raise ValueError(f"not an SEC address: {url}")
    request = urllib.request.Request(url, headers={
        "User-Agent": "research-script " + _saved("SEC_CONTACT_EMAIL"), "Accept-Encoding": "gzip"})
    for attempt in range(TRIES):
        with _turn:
            wait = _next[0] - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _next[0] = time.monotonic() + 1 / A_SECOND
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                body = reply.read()
                return gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code != 429 and e.code < 500:
                raise RuntimeError(f"the SEC refused the request ({e.code}): {url}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError(f"the SEC did not answer after {TRIES} tries: {url}")


def _each(function, items) -> pd.DataFrame:
    with ThreadPoolExecutor(AT_ONCE) as pool:
        rows = [r for part in pool.map(function, items) for r in part]
    out = pd.DataFrame(rows, columns=COLUMNS)
    for c in ("filed", "counted"):
        out[c] = pd.to_datetime(out[c])
    return out


def counts(ciks, start, end) -> pd.DataFrame:
    """The quick lookup, for reports filed from `start` to `end`."""
    end, start = check_open(end), str(start)

    def one(cik):
        body = _get(CONCEPT_URL.format(cik))
        found = json.loads(body)["units"].get("shares", []) if body else []
        return [(cik, x["filed"], x["end"], "", "", float(x["val"])) for x in found
                if start <= x["filed"] <= end and x["form"] in FORMS]
    return _each(one, sorted(set(ciks)))


def _filings(cik: int, start: str, end: str) -> list[tuple[str, str, str]]:
    """(day filed, report number, main file) of each report filed in the period."""
    body = _get(FILINGS_URL.format(f"CIK{cik:010d}.json"))
    if body is None:
        return []
    page = json.loads(body)["filings"]
    tables = [page["recent"]] + [json.loads(_get(FILINGS_URL.format(f["name"])))
                                 for f in page["files"] if f["filingTo"] >= start and f["filingFrom"] <= end]
    rows = {row[1:] for t in tables
            for row in zip(t["form"], t["filingDate"], t["accessionNumber"], t["primaryDocument"])
            if row[0] in FORMS and start <= row[1] <= end}
    return sorted(rows)


def read_report(body: bytes) -> list[tuple[str, str, str, float]]:
    """(day counted, class name, symbol, shares) for each class on a report's cover."""
    bare = lambda name: name.rsplit("}", 1)[-1]
    classes, days, shares, symbols = {}, {}, [], {}
    root = ET.fromstring(body)
    for x in root:
        if bare(x.tag) == "context":
            members = [m.text.strip().split(":")[-1] for m in x.iter() if bare(m.tag) == "explicitMember"]
            classes[x.get("id")] = "+".join(sorted(members))
            days[x.get("id")] = next((d.text.strip()[:10] for d in x.iter()
                                      if bare(d.tag) in ("instant", "endDate")), None)
    for x in root:
        where = x.get("contextRef")
        if bare(x.tag) == COUNT and x.text:
            shares.append((where, float(x.text)))
        elif bare(x.tag) == "TradingSymbol" and x.text:
            symbols[classes.get(where, "")] = x.text.strip().upper()
    return [(days[w], classes[w], symbols.get(classes[w], ""), n) for w, n in shares]


def reports(ciks, start, end) -> pd.DataFrame:
    """The cover page of every report filed from `start` to `end`, class by class."""
    end, start = check_open(end), str(start)

    def one(cik):
        rows = []
        for filed, number, page in _filings(cik, start, end):
            name = re.sub(r"\.htm$", "_htm.xml", page)
            body = _get(REPORT_URL.format(cik, number.replace("-", ""), name))
            if body:
                rows += [(cik, filed, *r) for r in read_report(body)]
        return rows
    return _each(one, sorted(set(ciks)))
