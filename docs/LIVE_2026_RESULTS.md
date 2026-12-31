# Early results on free data, 2026-01 to 2026-06

Written by `run_live_backtest.py`. The rules were fixed first: `docs/LIVE_2026_PLAN.md`. Free data, summary numbers only.

Checked. 1 daily return was put right by hand.

These results are **early**. A few months are too short to show skill, good or bad.

## Results

|  | $10m became | total | Sharpe, yearly | worst fall | trading costs |
|---|---:|---:|---:|---:|---:|
| Momentum | $14.55m | +45.5% | 1.97 | -13.3% | 0.2% |
| Mean reversion | $8.97m | -10.3% | -1.64 | -14.5% | 1.7% |
| S&P 500 (SPY), buy and hold | $10.95m | +9.5% | 1.12 | -8.9% |  |
| Treasury bills | $10.18m | +1.8% |  |  |  |

The same trades with every flagged jump counted as 0%:

|  | $10m became | total | Sharpe, yearly | worst fall | trading costs |
|---|---:|---:|---:|---:|---:|
| Momentum | $14.23m | +42.3% | 1.86 | -13.3% | 0.2% |
| Mean reversion | $9.03m | -9.7% | -1.55 | -13.7% | 1.7% |

What the walk-forward chose:

| months | Momentum | Mean reversion |
|---|---:|---:|
| 2026-01 to 2026-02 | 12 months | 10 days |
| 2026-03 to 2026-04 | 9 months | 5 days |
| 2026-05 to 2026-06 | 12 months | 10 days |

## Did the loss estimates hold up?

### 95%: about 1 day in 20 should go past the line

|  | days past the line | expected | right number? | spread out? | expected shortfall said | real average |
|---|---:|---:|---:|---:|---:|---:|
| Momentum: first version | 11 of 123 | 6.2 | passed (6.9%) | passed (13.9%) | 4.91% | 4.82% |
| Momentum: first version, trading costs left out | 11 of 123 | 6.2 | passed (6.9%) | passed (13.9%) | 4.91% | 4.82% |
| Momentum: second version, adjusted for recent weeks | 8 of 123 | 6.2 | passed (46.4%) | passed (28.9%) | 5.23% | 5.14% |
| Mean reversion: first version | 23 of 123 | 6.2 | FAILED (0.0%) | passed (28.2%) | 1.32% | 1.35% |
| Mean reversion: first version, trading costs left out | 23 of 123 | 6.2 | FAILED (0.0%) | passed (28.2%) | 1.32% | 1.34% |
| Mean reversion: second version, adjusted for recent weeks | 2 of 123 | 6.2 | FAILED (4.7%) | passed (79.6%) | 2.62% | 2.01% |

### 99%: about 1 day in 100 should go past the line

|  | days past the line | expected | right number? | spread out? | expected shortfall said | real average |
|---|---:|---:|---:|---:|---:|---:|
| Momentum: first version | 1 of 123 | 1.2 | passed (82.9%) | passed (89.8%) | 8.97% | 9.11% |
| Momentum: first version, trading costs left out | 1 of 123 | 1.2 | passed (82.9%) | passed (89.8%) | 8.97% | 9.11% |
| Momentum: second version, adjusted for recent weeks | 2 of 123 | 1.2 | passed (52.2%) | passed (79.6%) | 7.95% | 6.89% |
| Mean reversion: first version | 3 of 123 | 1.2 | passed (17.5%) | passed (69.7%) | 2.26% | 2.07% |
| Mean reversion: first version, trading costs left out | 3 of 123 | 1.2 | passed (17.5%) | passed (69.7%) | 2.26% | 2.07% |
| Mean reversion: second version, adjusted for recent weeks | 0 of 123 | 1.2 | passed (11.6%) | passed (100.0%) |  |  |

## Companies

3,000 places on 6 monthly lists went to 562 companies. 1 of them was new to the market and has a temporary number.

On a list, and left the market:

| company | last day | how | return on leaving |
|---|---:|---:|---:|
| EXAS | 2026-03-20 | bought | +0.1% |
| HOLX | 2026-04-06 | bought | +0.0% (terms not found) |
| CTRA | 2026-05-06 | bought | -2.6% |

## What this cannot tell you

- Whether the strategies have skill. There are too few months.
- What CRSP's data would show. It will be run again on CRSP's when that is out, and both will be kept.
- How new companies did in their first months. They join the list only after their first report.
- With so few days, only about 1 should go past the 99% line even when an estimate is right, so those tests say little.
