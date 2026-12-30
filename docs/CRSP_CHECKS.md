# Checks on the CRSP results, 2005-03 to 2017-12

Written by `run_crsp_checks.py`. 2018-2025 has not been opened.

## 1. Mean reversion, worked out a second way

| | engine | second calculation |
|---|---:|---:|
| $10m became | $11,643,976.46 | $11,643,976.46 |
| version chosen | 154 test months | the same in 154 |

Biggest difference on any of 3,233 days: 2.2e-15 of the account. Delistings with no return in the raw files: 6.

## 2. Skill or luck

| | lead a year | luck alone does this well | likely range of the true lead | lead needed to rule out luck |
|---|---:|---:|---:|---:|
| Momentum against the S&P 500 | -0.0% | 52% | -7.1% to +7.0% | +5.9% |
| Mean reversion against the S&P 500 | -6.8% | 92% | -15.2% to +3.8% | +9.2% |
| Mean reversion against Treasury bills | +0.0% | 48% | -4.6% to +5.6% | +4.5% |
| Mean reversion with no trading costs, against Treasury bills | +5.1% | 4% | +0.2% to +11.1% | +4.7% |

5,000 replays of the daily lead in random blocks, 20 days long on average, in a world where the average lead is zero. Under 5% in the second column would be hard to put down to luck. The range holds 95% of the replays. With no costs, $10m became $21,914,366.

The last row is borderline: 5% with 60-day blocks, 8% with 120-day blocks, and 16% without 2008 and 2009 (checked 2026-12-29).

## 3. The usual tests

| t-stat | against the S&P 500 | against Treasury bills |
|---|---:|---:|
| Momentum | 0.24 | 1.51 |
| Mean reversion | -1.55 | 0.19 |

Above 2 is the usual line.

| Reality Check | best version | its lead a year | chance does this well | Hansen's version |
|---|---|---:|---:|---:|
| 11 versions against the S&P 500 | momentum, 9 months | +1.7% | 77% | 74% |
| 3 versions against Treasury bills | mean reversion, 5 days | +1.0% | 55% | 55% |

Deflated Sharpe: the best of 11 versions is momentum, 9 months, Sharpe 0.45. Chance alone would give a best of about 0.45. Score 50%; 95% is the usual line.

## 4. Known patterns

| | market | small | cheap | momentum | share of ups and downs explained |
|---|---:|---:|---:|---:|---:|
| Momentum | 1.17 (t 34.0) | 0.14 (t 3.1) | 0.04 (t 0.7) | 0.56 (t 14.0) | 84% |
| Mean reversion | 0.12 (t 4.5) | -0.05 (t -1.1) | -0.04 (t -0.7) | -0.04 (t -1.0) | 6% |
| Mean reversion with no trading costs | 0.12 (t 4.5) | -0.06 (t -1.2) | -0.04 (t -0.7) | -0.04 (t -0.9) | 6% |

| | above Treasury bills, a year | left over, a year | t-stat | careful t-stat |
|---|---:|---:|---:|---:|
| Momentum | +9.7% | -1.8% | -0.71 | -0.67 |
| Mean reversion | +0.5% | -0.5% | -0.19 | -0.20 |
| Mean reversion with no trading costs | +5.4% | +4.4% | 1.66 | 1.75 |

An amount of 1.00 moves one for one with that pattern. Left over is what the four patterns do not explain; a t-stat above 2 would suggest something new. Simple averages, not compounded. The careful t-stat allows for days that depend on the 20 before (Newey-West).
