"""Names and tickers (task 9).

Everything is keyed by permno. A ticker is reused by different companies over
the years, and one company changes ticker (and name) over its life, so a
ticker is never a key: nothing joins or groups on it.

Names come from crsp.stksecurityinfohist, where each row is in force from
SecInfoStartDt to SecInfoEndDt (inclusive). Each daily row gets the name row in
force ON THAT DATE: never the latest name, never a later one. A date with no
name row in force gets no name (`name_found` False); it is not filled from
the next row.

Added columns (display only, except the five share-type fields and siccd,
which tasks 10 and 11 read as of the date):

  ticker, issuernm, securitynm, primaryexch, siccd,
  sharetype, securitytype, securitysubtype, usincflg, issuertype,
  name_found

The daily file's own permco is kept; the names file's permco is not added.

Join check: if two name rows for one permno were in force on the same date,
a date-range join would give that day twice. The spans are checked for
overlap first (that fails loudly), the as-of join is done, and then the usual
one-row-per-permno-and-date check runs.
"""
from __future__ import annotations

import pandas as pd

from .checks import KEY, DuplicateKeyError, assert_unique_keys

DATE = "dlycaldt"
START, END = "secinfostartdt", "secinfoenddt"
NAME_COLS = ("ticker", "issuernm", "securitynm", "primaryexch", "siccd",
             "sharetype", "securitytype", "securitysubtype", "usincflg",
             "issuertype")


def assert_spans_dont_overlap(names: pd.DataFrame) -> pd.DataFrame:
    n = names.sort_values(["permno", START])
    prev_end = n.groupby("permno")[END].shift(1)
    bad = n[START] <= prev_end
    if bad.any():
        examples = n.loc[bad, ["permno", START, END]].head(5).to_dict("records")
        raise DuplicateKeyError(
            f"names: {int(bad.sum())} name rows start before the previous row "
            f"for the same permno ends, so one date would get two names. "
            f"First: {examples}")
    return names


def attach_names(daily: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    spans = names[["permno", START, END, *NAME_COLS]].drop_duplicates()
    assert_spans_dont_overlap(spans)

    left = daily.reset_index(drop=True)
    left["_row"] = left.index
    right = spans.astype({START: left[DATE].dtype, END: left[DATE].dtype,
                          "permno": left["permno"].dtype}).sort_values(START)
    out = pd.merge_asof(left.sort_values(DATE), right, left_on=DATE, right_on=START,
                        by="permno", direction="backward")
    out = out.sort_values("_row").drop(columns="_row").reset_index(drop=True)
    assert_unique_keys(out, "names join (task 9)")

    # the latest span that started on or before the date may already have ended
    in_force = out[END].notna() & (out[DATE] <= out[END])
    out.loc[~in_force, list(NAME_COLS)] = pd.NA
    out["name_found"] = in_force.to_numpy(bool)
    return out.drop(columns=[START, END])
