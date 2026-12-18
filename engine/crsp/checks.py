"""The one-row-per-key check, run after every join in the pipeline (task 3.4).

A join that matches a row to two partners silently doubles it. Nothing
downstream notices: a doubled day counts twice in every average and every
portfolio return. So after each join the pipeline calls `assert_unique_keys`,
and a fan-out stops the run with the offending keys in the message.
"""
from __future__ import annotations

import pandas as pd

KEY = ("permno", "dlycaldt")


class DuplicateKeyError(AssertionError):
    """A permno and date appear more than once after a pipeline step."""


def assert_unique_keys(frame: pd.DataFrame, step: str,
                       keys: tuple[str, ...] = KEY) -> pd.DataFrame:
    """Raise if any combination of `keys` appears more than once. Returns the
    frame unchanged, so it can sit inline after a merge."""
    missing = [k for k in keys if k not in frame.columns]
    if missing:
        raise DuplicateKeyError("after {}: key column(s) {} not in the frame"
                                .format(step, missing))
    dup = frame.duplicated(list(keys), keep=False)
    if dup.any():
        examples = (frame.loc[dup, list(keys)].drop_duplicates()
                    .head(5).to_dict("records"))
        raise DuplicateKeyError(
            "after {}: {} rows share a {} with another row. First keys: {}"
            .format(step, int(dup.sum()), "+".join(keys), examples))
    return frame
