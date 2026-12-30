# CRSP data quality, 2025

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
| Every row has the name in force that day | 0 | pass |
| Every month lists 500 companies | 0 | pass |
| No company listed twice in a month | 0 | pass |
| Poison test: nothing reads the future (cutoff 2025-07-01, data 2025 to 2025) | 0 | pass |

## Rows downloaded

| | Count |
|---|---:|
| daily | 2,541,801 |
| names | 14,187 |
| delistings | 709 |
| distributions | 37,009 |
| stocks (permno) in the daily file | 11,397 |
| trading days | 250 |

## Duplicates (task 3)

| | Count |
|---|---:|
| exact repeats removed | 0 |
| conflicting rows removed | 0 |
| rows sent to review, no clear match | 0 |

## Prices and returns (task 4)

| | Count |
|---|---:|
| no-trade days | 33,982 |
| missing or zero prices | 3,227 |
| returns below -100% | 0 |

## Gaps (task 5)

| | Count |
|---|---:|
| missing stock-days | 3,227 |
| of those, days with no CRSP row at all | 0 |
| separate gaps | 64 |
| gaps longer than 10 trading days | 42 |
| stocks frozen at some point | 42 |
| frozen stock-days | 2,740 |

## Extreme jumps (task 6)

| | Count |
|---|---:|
| days flagged | 1,417 |
| by the usual-move rule | 895 |
| by the new-stock rule | 522 |
| flagged on a split day | 8 |
| bounced back the next day | 863 |

## Returns rebuilt from prices, splits and dividends (task 7)

| | Count |
|---|---:|
| match | 2,526,398 |
| mismatch | 0 |
| cannot rebuild (paid in other securities) | 59 |
| nothing to compare | 14,632 |

## Delistings (task 8)

| | Count |
|---|---:|
| delistings | 712 |
| dropped or shut down | 383 |
| bought or merged | 326 |
| kind not known | 3 |
| missing return, dropped or shut down | 17 |
| missing return, bought or merged | 0 |

## Names (task 9)

| | Count |
|---|---:|
| stocks whose ticker changed | 207 |

## Monthly universe (task 11)

| | Count |
|---|---:|
| months built | 11 |
| companies listed, all months | 5,500 |

## Notes

- Every stock counts as new until it has 60 returns, and the data starts in January 2025. That inflates the new-stock jump count until about the end of March 2025.
- January 2025 has no universe list: it would need the December before.
- A delisting whose kind is not known already has a CRSP return, so no default was needed. One without a return would have stopped the run.
- Missing delisting returns were filled with -1.00 (dropped or shut down) or 0.00 (bought or merged).
