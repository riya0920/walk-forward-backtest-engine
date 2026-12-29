# CRSP data quality, 2000-2025

Counts only, no CRSP rows. Written by `run_crsp_quality.py`.

**Failures: 0** of 12 checks.

## Checks

| Check | Problems | Result |
|---|---:|---|
| Every downloaded row is accounted for | 0 | pass |
| Original columns unchanged | 0 | pass |
| One row per stock and day | 0 | pass |
| No unresolved duplicate conflicts | 0 | pass |
| No return below -100% | 0 | pass |
| Rebuilt returns match CRSP's (tolerance 0.001) | 0 | pass |
| Every delisting has a return to use | 0 | pass |
| No rows after a stock's delisting | 0 | pass |
| Every row has the name in force that day (delisting rows skipped) | 0 | pass |
| Every month lists 500 companies | 0 | pass |
| No company listed twice in a month | 0 | pass |
| Poison test: nothing reads the future (cutoff 2015-01-01, data 2014 to 2015) | 0 | pass |

## Rows downloaded

| | Count |
|---|---:|
| daily | 49,875,213 |
| names | 121,149 |
| delistings | 14,618 |
| distributions | 552,234 |
| stocks (permno) in the daily file | 25,306 |
| trading days | 6,539 |

## Duplicates (task 3)

| | Count |
|---|---:|
| exact repeats removed | 0 |
| conflicting rows removed | 0 |
| rows sent to review, no clear match | 0 |

## Prices and returns (task 4)

| | Count |
|---|---:|
| no-trade days | 1,573,216 |
| missing or zero prices | 631,618 |
| returns below -100% | 0 |

## Gaps (task 5)

| | Count |
|---|---:|
| missing stock-days | 631,618 |
| of those, days with no CRSP row at all | 0 |
| separate gaps | 2,743 |
| gaps longer than 10 trading days | 714 |
| stocks frozen at some point | 682 |
| frozen stock-days | 621,033 |

## Extreme jumps (task 6)

| | Count |
|---|---:|
| days flagged | 18,224 |
| by the usual-move rule | 17,057 |
| by the new-stock rule | 1,167 |
| flagged on a split day | 38 |
| bounced back the next day | 10,314 |

## Returns rebuilt from prices, splits and dividends (task 7)

| | Count |
|---|---:|
| match | 49,201,882 |
| mismatch | 0 |
| cannot rebuild (paid in other securities) | 1,244 |
| nothing to compare | 657,466 |

## Delistings (task 8)

| | Count |
|---|---:|
| delistings | 14,621 |
| dropped or shut down | 6,909 |
| bought or merged | 7,709 |
| kind not known | 3 |
| missing return, dropped or shut down | 699 |
| missing return, bought or merged | 4 |

## Names (task 9)

| | Count |
|---|---:|
| stocks whose ticker changed | 3,498 |

## Monthly universe (task 11)

| | Count |
|---|---:|
| months built | 311 |
| companies listed, all months | 155,500 |

## Notes

- Every stock counts as new until it has 60 returns, and the data starts in January 2000. That inflates the new-stock jump count until about the end of March 2000.
- January 2000 has no universe list: it would need the December before.
- A delisting whose kind is not known already has a CRSP return, so no default was needed. One without a return would have stopped the run.
- Missing delisting returns were filled with -1.00 (dropped or shut down) or 0.00 (bought or merged).
