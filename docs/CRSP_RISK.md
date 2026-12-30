# How much could the account lose on a bad day?

Written by `run_crsp_risk.py`. The rules were fixed first: `docs/RISK_PLAN.md`. Real CRSP data, summary numbers only. Every loss is for one trading day, and dollars are for a $10 million account.

## The latest stocks

Stocks held at the close of 2025-12-31, put through the 500 trading days before.

|  | loss not passed on most days (VaR) | average loss on the days that are worse (ES) |
|---|---:|---:|
| Momentum, 95% | 3.0%, $296,558 | 4.7%, $472,200 |
| Momentum, 99% | 5.5%, $545,515 | 7.2%, $718,426 |
| Mean reversion, 95% | 1.1%, $106,186 | 1.5%, $147,298 |
| Mean reversion, 99% | 1.7%, $173,197 | 2.2%, $217,154 |

## Did the estimates hold up?

### 95%: about 1 day in 20 should go past the line

|  | days past the line | expected | share | right number? | spread out? |
|---|---:|---:|---:|---:|---:|
| Momentum, 2005 to 2017 | 214 of 3,233 | 162 | 6.62% | FAILED (0.0%) | FAILED (0.0%) |
| Momentum, 2018 to 2025 | 149 of 2,011 | 101 | 7.41% | FAILED (0.0%) | FAILED (0.0%) |
| Momentum, 2005 to 2025 | 363 of 5,244 | 262 | 6.92% | FAILED (0.0%) | FAILED (0.0%) |
| Mean reversion, 2005 to 2017 | 259 of 3,233 | 162 | 8.01% | FAILED (0.0%) | FAILED (0.0%) |
| Mean reversion, 2018 to 2025 | 159 of 2,011 | 101 | 7.91% | FAILED (0.0%) | FAILED (0.0%) |
| Mean reversion, 2005 to 2025 | 418 of 5,244 | 262 | 7.97% | FAILED (0.0%) | FAILED (0.0%) |

Average loss on the days past the line:

|  | expected shortfall said | real average |
|---|---:|---:|
| Momentum, 2005 to 2017 | 2.55% | 2.88% |
| Momentum, 2018 to 2025 | 3.16% | 3.32% |
| Momentum, 2005 to 2025 | 2.80% | 3.06% |
| Mean reversion, 2005 to 2017 | 1.02% | 1.06% |
| Mean reversion, 2018 to 2025 | 1.33% | 1.40% |
| Mean reversion, 2005 to 2025 | 1.14% | 1.19% |

### 99%: about 1 day in 100 should go past the line

|  | days past the line | expected | share | right number? | spread out? |
|---|---:|---:|---:|---:|---:|
| Momentum, 2005 to 2017 | 68 of 3,233 | 32 | 2.10% | FAILED (0.0%) | passed (7.0%) |
| Momentum, 2018 to 2025 | 39 of 2,011 | 20 | 1.94% | FAILED (0.0%) | FAILED (4.4%) |
| Momentum, 2005 to 2025 | 107 of 5,244 | 52 | 2.04% | FAILED (0.0%) | FAILED (0.8%) |
| Mean reversion, 2005 to 2017 | 41 of 3,233 | 32 | 1.27% | passed (14.1%) | FAILED (1.5%) |
| Mean reversion, 2018 to 2025 | 32 of 2,011 | 20 | 1.59% | FAILED (1.4%) | FAILED (0.1%) |
| Mean reversion, 2005 to 2025 | 73 of 5,244 | 52 | 1.39% | FAILED (0.7%) | FAILED (0.0%) |

Average loss on the days past the line:

|  | expected shortfall said | real average |
|---|---:|---:|
| Momentum, 2005 to 2017 | 3.66% | 4.16% |
| Momentum, 2018 to 2025 | 4.31% | 4.86% |
| Momentum, 2005 to 2025 | 3.90% | 4.41% |
| Mean reversion, 2005 to 2017 | 1.86% | 1.75% |
| Mean reversion, 2018 to 2025 | 2.48% | 2.36% |
| Mean reversion, 2005 to 2025 | 2.13% | 2.02% |

### Days past the line, year by year

|  | trading days | Momentum, 95% | Momentum, 99% | Mean reversion, 95% | Mean reversion, 99% |
|---|---:|---:|---:|---:|---:|
| 2005 | 213 | 22 | 7 | 17 | 1 |
| 2006 | 251 | 19 | 6 | 24 | 4 |
| 2007 | 251 | 29 | 10 | 16 | 2 |
| 2008 | 253 | 45 | 24 | 53 | 9 |
| 2009 | 252 | 6 | 0 | 16 | 2 |
| 2010 | 252 | 0 | 0 | 1 | 0 |
| 2011 | 252 | 17 | 4 | 24 | 4 |
| 2012 | 250 | 3 | 1 | 16 | 0 |
| 2013 | 252 | 8 | 0 | 10 | 1 |
| 2014 | 252 | 22 | 7 | 25 | 8 |
| 2015 | 252 | 20 | 6 | 28 | 2 |
| 2016 | 252 | 13 | 3 | 19 | 7 |
| 2017 | 251 | 10 | 0 | 10 | 1 |
| 2018 | 251 | 36 | 12 | 14 | 4 |
| 2019 | 252 | 11 | 1 | 22 | 3 |
| 2020 | 253 | 25 | 10 | 33 | 11 |
| 2021 | 252 | 11 | 0 | 13 | 1 |
| 2022 | 251 | 24 | 4 | 27 | 5 |
| 2023 | 250 | 6 | 0 | 7 | 1 |
| 2024 | 252 | 9 | 6 | 17 | 3 |
| 2025 | 250 | 27 | 6 | 26 | 4 |

## 2008 and March 2020

### 2008

|  | total | in dollars | worst fall | worst day | on S&P 500 moves |
|---|---:|---:|---:|---:|---:|
| Momentum: what the account went through | -43.9% | -4.4m | -57.8% | -10.6% |  |
| Momentum: the latest stocks | -41.8% | -4.2m | -54.0% | -9.4% | 49.7% (25 of 50 not trading yet) |
| Mean reversion: what the account went through | +28.2% | +2.8m | -15.0% | -4.4% |  |
| Mean reversion: the latest stocks | +7.4% | +0.7m | -3.5% | -0.9% | 30.3% (30 of 100 not trading yet) |
| S&P 500 | -36.8% | -3.7m | -47.6% | -9.8% |  |

### March 2020

|  | total | in dollars | worst fall | worst day | on S&P 500 moves |
|---|---:|---:|---:|---:|---:|
| Momentum: what the account went through | -15.9% | -1.6m | -31.6% | -12.5% |  |
| Momentum: the latest stocks | -13.7% | -1.4m | -29.2% | -12.5% | 26.7% (13 of 50 not trading yet) |
| Mean reversion: what the account went through | -3.0% | -0.3m | -18.5% | -5.3% |  |
| Mean reversion: the latest stocks | +0.3% | +0.0m | -1.1% | -1.0% | 10.0% (10 of 100 not trading yet) |
| S&P 500 | -12.5% | -1.2m | -28.3% | -10.9% |  |

## What this cannot tell you

- The estimates only know the past 500 days. A kind of crash that is not in them comes as a surprise.
- They are for one day. Losses over several bad days in a row can be much larger.
- They count price moves only, not trading costs or stocks that become impossible to sell.
- Stocks with no price on a past day got the S&P 500's move, which is usually calmer. On average this was 2.2% of the mean reversion estimate (at most 9.3%) and 1.4% of the momentum estimate (at most 12.9%).
- In the replays, stocks that were not trading yet also got the S&P 500's move, so the 2008 replay of the latest stocks is rough.
