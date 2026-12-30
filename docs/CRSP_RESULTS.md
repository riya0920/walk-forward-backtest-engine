# Results on real CRSP data, 2005-03 to 2017-12

Written by `run_crsp_backtest.py`. Test months only, after costs. The rules are in [CRSP_BACKTEST_PLAN.md](CRSP_BACKTEST_PLAN.md).

**2018-2025 has not been opened.** 77 test windows of 2 months.

## Results

|  | $10m became | a year | Sharpe | worst fall | trading cost a year |
|---|---:|---:|---:|---:|---:|
| Momentum | $28.6m | +8.5% | 0.42 | -61% | 1.0% |
| Mean reversion | $11.6m | +1.2% | 0.05 | -35% | 4.9% |
| S&P 500 (SPY), buy and hold | $28.7m | +8.6% | 0.47 | -55% | 0.0% |
| Treasury bills | $11.6m | +1.2% |  |  |  |

## The same trades with every flagged jump counted as 0%

|  | $10m became | a year | Sharpe | worst fall | trading cost a year |
|---|---:|---:|---:|---:|---:|
| Momentum | $27.2m | +8.1% | 0.40 | -61% | 1.0% |
| Mean reversion | $11.3m | +1.0% | 0.03 | -35% | 4.9% |

## Year by year (first and last years may be partial)

|  | Momentum | Mean reversion | S&P 500 (SPY) |
|---|---:|---:|---:|
| 2005 | +18.0% | -0.3% | +4.9% |
| 2006 | +8.8% | +0.1% | +15.8% |
| 2007 | +30.3% | +3.3% | +5.1% |
| 2008 | -43.9% | +28.2% | -36.8% |
| 2009 | +4.3% | +10.6% | +26.4% |
| 2010 | +21.0% | +7.1% | +15.1% |
| 2011 | -1.9% | -1.0% | +1.9% |
| 2012 | +14.7% | -10.7% | +16.0% |
| 2013 | +46.0% | -3.9% | +32.3% |
| 2014 | +10.6% | -5.4% | +13.5% |
| 2015 | +1.1% | -4.5% | +1.3% |
| 2016 | +10.5% | -1.1% | +12.0% |
| 2017 | +19.2% | -2.0% | +21.7% |

## What the walk-forward chose

|  | times each version was chosen |
|---|---:|
| Momentum | 9 months: 30, 6 months: 22, 12 months: 13, 3 months: 12 |
| Mean reversion | 5 days: 32, 21 days: 26, 10 days: 19 |

## Other counts

|  | trade days | holdings delisted | trades postponed | closed after 10 days with no price | borrowing fee, total | interest earned, total |
|---|---:|---:|---:|---:|---:|---:|
| Momentum | 154 | 83 | 1 | 0 | 0.0% | 0.1% |
| Mean reversion | 670 | 41 | 6 | 1 | 3.2% | 14.8% |
