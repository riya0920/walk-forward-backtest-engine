# Two checks on the CRSP results, 2005-03 to 2017-12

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
