# Final exam on real CRSP data, 2018-01 to 2025-12

Written by `run_crsp_backtest.py`. Test months only, after costs. The rules are in [CRSP_BACKTEST_PLAN.md](CRSP_BACKTEST_PLAN.md).

**Opened once.** 48 test windows of 2 months.

## Results

|  | $10m became | a year | Sharpe | worst fall | trading cost a year |
|---|---:|---:|---:|---:|---:|
| Momentum | $32.4m | +15.9% | 0.59 | -37% | 0.8% |
| Mean reversion | $12.2m | +2.6% | 0.07 | -24% | 3.8% |
| S&P 500 (SPY), buy and hold | $28.9m | +14.2% | 0.65 | -34% | 0.0% |
| Treasury bills | $12.2m | +2.5% |  |  |  |

## The same trades with every flagged jump counted as 0%

|  | $10m became | a year | Sharpe | worst fall | trading cost a year |
|---|---:|---:|---:|---:|---:|
| Momentum | $31.0m | +15.2% | 0.57 | -36% | 0.8% |
| Mean reversion | $12.5m | +2.9% | 0.09 | -23% | 3.8% |

## Year by year (first and last years may be partial)

|  | Momentum | Mean reversion | S&P 500 (SPY) |
|---|---:|---:|---:|
| 2018 | -0.3% | +4.8% | -4.9% |
| 2019 | +23.8% | +0.1% | +31.2% |
| 2020 | +47.5% | +14.2% | +18.4% |
| 2021 | +8.6% | +1.8% | +28.7% |
| 2022 | -15.7% | +8.4% | -18.2% |
| 2023 | +14.6% | +3.3% | +26.2% |
| 2024 | +36.4% | -4.8% | +24.9% |
| 2025 | +24.6% | -5.8% | +17.7% |

## What the walk-forward chose

|  | times each version was chosen |
|---|---:|
| Momentum | 6 months: 21, 9 months: 11, 12 months: 9, 3 months: 7 |
| Mean reversion | 21 days: 19, 10 days: 15, 5 days: 14 |

## Other counts

|  | trade days | holdings delisted | trades postponed | closed after 10 days with no price | borrowing fee, total | interest earned, total |
|---|---:|---:|---:|---:|---:|---:|
| Momentum | 96 | 18 | 0 | 0 | 0.0% | 0.1% |
| Mean reversion | 418 | 10 | 0 | 0 | 2.0% | 19.9% |

## Skill or luck

|  | lead a year | chance does this well | likely range of the true lead | t-stat |
|---|---:|---:|---:|---:|
| Momentum against the S&P 500 | +1.5% | 40% | -8.6% to +12.2% | 0.55 |
| Mean reversion against the S&P 500 | -10.2% | 96% | -20.2% to +1.2% | -1.69 |
| Mean reversion against Treasury bills | +0.0% | 49% | -7.3% to +8.3% | 0.20 |
