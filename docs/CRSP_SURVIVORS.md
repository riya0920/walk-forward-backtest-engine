# How much would survivorship bias have flattered the results?

Written by `run_crsp_survivors.py`. Real CRSP data, summary numbers only. After trading costs.

These runs cheat on purpose. They pick only from stocks still trading on 2025-12-31, which nobody could have known at the time. They measure the size of the bias and are not results of the strategies.

2018 to 2025 had already been opened for the final exam, so this run did not use up any unseen data.

Of the 500 companies on the real list, these were still trading at the end: 288 of the March 2005 list, 436 of the January 2018 list.

## March 2005 to December 2017

|  | $10m became | a year | Sharpe |
|---|---:|---:|---:|
| Everything on the list: the real lists | $33.3m | +9.8% | 0.51 |
| Everything on the list: survivors, lists refilled to 500 | $39.2m | +11.2% | 0.56 |
| Everything on the list: survivors, lists not refilled | $35.8m | +10.5% | 0.54 |
| Momentum: the real lists | $28.6m | +8.5% | 0.42 |
| Momentum: survivors, lists refilled to 500 | $35.0m | +10.3% | 0.48 |
| Momentum: survivors, lists not refilled | $26.3m | +7.8% | 0.39 |
| Mean reversion: the real lists | $11.6m | +1.2% | 0.05 |
| Mean reversion: survivors, lists refilled to 500 | $8.3m | -1.4% | -0.24 |
| Mean reversion: survivors, lists not refilled | $13.5m | +2.3% | 0.18 |

What survivors only added, against the real lists:

|  | added a year | 95% range | t-stat |
|---|---:|---:|---:|
| Everything on the list: survivors, lists refilled to 500 | +1.3% | +0.3% to +2.3% | 2.60 |
| Everything on the list: survivors, lists not refilled | +0.6% | -0.1% to +1.3% | 1.60 |
| Momentum: survivors, lists refilled to 500 | +1.6% | -2.3% to +5.6% | 0.84 |
| Momentum: survivors, lists not refilled | -0.7% | -4.2% to +3.0% | -0.37 |
| Mean reversion: survivors, lists refilled to 500 | -2.6% | -5.0% to -0.2% | -1.87 |
| Mean reversion: survivors, lists not refilled | +1.1% | -1.1% to +3.3% | 0.68 |

## January 2018 to December 2025

|  | $10m became | a year | Sharpe |
|---|---:|---:|---:|
| Everything on the list: the real lists | $23.0m | +11.0% | 0.50 |
| Everything on the list: survivors, lists refilled to 500 | $23.5m | +11.3% | 0.51 |
| Everything on the list: survivors, lists not refilled | $23.2m | +11.1% | 0.50 |
| Momentum: the real lists | $32.4m | +15.9% | 0.59 |
| Momentum: survivors, lists refilled to 500 | $34.0m | +16.6% | 0.61 |
| Momentum: survivors, lists not refilled | $32.7m | +16.0% | 0.60 |
| Mean reversion: the real lists | $12.2m | +2.6% | 0.07 |
| Mean reversion: survivors, lists refilled to 500 | $11.8m | +2.1% | 0.04 |
| Mean reversion: survivors, lists not refilled | $12.8m | +3.1% | 0.11 |

What survivors only added, against the real lists:

|  | added a year | 95% range | t-stat |
|---|---:|---:|---:|
| Everything on the list: survivors, lists refilled to 500 | +0.3% | -0.2% to +0.8% | 1.40 |
| Everything on the list: survivors, lists not refilled | +0.1% | -0.2% to +0.5% | 0.82 |
| Momentum: survivors, lists refilled to 500 | +0.6% | -2.2% to +3.7% | 0.43 |
| Momentum: survivors, lists not refilled | +0.1% | -2.8% to +3.1% | 0.03 |
| Mean reversion: survivors, lists refilled to 500 | -0.4% | -4.0% to +3.3% | -0.24 |
| Mean reversion: survivors, lists not refilled | +0.5% | -1.6% to +2.9% | 0.51 |

The 95% range comes from replaying the daily differences in random blocks, as in `docs/CRSP_CHECKS.md`. A range that includes 0% means the difference could be chance.

Refilling brings in smaller companies than the real list had, so part of the refilled gap can come from company size and not only from survival.
