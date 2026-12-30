# Walk-Forward Backtesting Engine

A backtesting engine in Python that I used to test two well-known trading
strategies on real US stock data from 2000 to 2025. I wanted to know if either
one beats just buying the S&P 500, and if it does, whether that could simply be
luck.

Short answer: I didn't find any skill. Momentum finished ahead of the S&P 500 in
the final test, but chance does that well 40% of the time. Mean reversion made
about the same as Treasury bills.

## Results

![Line charts of what $10 million became in 2005 to 2017 and 2018 to 2025. Momentum and the S&P 500 end close together in both, and mean reversion ends level with Treasury bills.](docs/charts/growth.png)

Every strategy starts with a pretend $10 million and pays trading costs. I kept
2018 to 2025 closed until the rules were final, then ran those years once:

| 2018 to 2025 | $10m became | Per year | Sharpe | Worst fall |
|---|---:|---:|---:|---:|
| Momentum | $32.4m | 15.9% | 0.59 | -37% |
| S&P 500 | $28.9m | 14.2% | 0.65 | -34% |
| Mean reversion | $12.2m | 2.6% | 0.07 | -24% |
| Treasury bills | $12.2m | 2.5% | | |

These are the years I looked at first, while I was still settling the rules:

| Mar 2005 to 2017 | $10m became | Per year | Sharpe | Worst fall |
|---|---:|---:|---:|---:|
| Momentum | $28.6m | 8.5% | 0.42 | -61% |
| S&P 500 | $28.7m | 8.6% | 0.47 | -55% |
| Mean reversion | $11.6m | 1.2% | 0.05 | -35% |
| Treasury bills | $11.6m | 1.2% | | |

Momentum made more money than the S&P 500 in the second period, but it had a
lower Sharpe ratio and a slightly bigger worst fall. Most of the difference came
from 2020, when it gained 47.5% against 18.4%. Over the other seven years
together it was behind.

The S&P 500 here is the SPY fund, with dividends.

## The strategies

Both choose from the 500 largest US companies, and that list is remade every
month.

Momentum buys the 50 stocks that rose the most over the past 3, 6, 9 or 12
months, leaving out the latest month, and trades once a month. The thinking is
that people react slowly, so good news takes a while to reach the price.

Mean reversion is the opposite and works over a shorter time. It buys the 50
stocks that fell the most over the past 5, 10 or 21 trading days, bets against
the 50 that rose the most, and trades once a week. The thinking there is that
people overreact, so prices fall too far and then come back.

## How the test works

The engine decides after the market closes and trades at the next morning's
open, so it never trades on a price it couldn't have known. To check this, I
replaced every price after a certain date with garbage and ran it again. Nothing
before that date changed.

The data comes from CRSP and includes companies that later went bust or were
bought. Leaving those out would make any strategy look better than it was.

Each trade has a cost, and it goes up when the trade is large compared with how
much of that stock normally changes hands. For mean reversion this mattered a
lot. Costs took 3.8% a year from 2018 to 2025, and before costs it had looked
much better in the earlier years.

The lookback (3 months, 6 months and so on) is picked by walking forward. It
trains on 36 months, checks the best two on the next 12, skips a month, then
trades the winner for 2 months. Then everything moves up by 2 months and starts
again. Only those 2-month test periods count in the results.

![Timeline of the first five rounds. Each trains on 36 months, validates on 12, skips one and tests on 2, then moves forward 2 months.](docs/charts/walk_forward.png)

## Was it luck?

I took each strategy's daily lead over the S&P 500, removed the average so there
was no real advantage left, and shuffled the days 5,000 times. Then I counted how
often the shuffled version did as well as the real one. Below 5% would have been
interesting. Momentum came out at 52% for 2005 to 2017 and 40% for 2018 to 2025.
Mean reversion, compared with Treasury bills, was 48% and 49%.

![Histogram of 5,000 results made by chance. 40% of them are as good as momentum's real lead of 1.5% a year, or better.](docs/charts/luck.png)

I also ran White's Reality Check on all 11 versions I tried up to 2017 (77%), a
deflated Sharpe ratio, and a comparison with known patterns like company size and
value. They all point the same way. The numbers are in
[docs/CRSP_CHECKS.md](docs/CRSP_CHECKS.md).

## What to keep in mind

Trading costs are estimated, and so is the 0.5% a year for borrowing shares to
bet against. Taxes aren't included. CRSP sometimes fixes old data later, and I
used the fixed version.

Two smaller rules were decided after I had seen results up to 2017: selling a
momentum stock as soon as it leaves the top 500, and giving up on a stock after
10 days without a price. Both were set before I opened 2018 to 2025.

Those years aren't unseen anymore, so a changed strategy would have to be tested
on data from 2026 on.

## Running it

The tests use small made-up tables, so you can run them without any data:

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

For the real results you need a WRDS account with CRSP access, a saved login, and
Python 3.12. The data is licensed, so it isn't in this repo.

```bash
pip install -r requirements.txt -r requirements-crsp.txt
python -m engine.crsp.loader --all
python -m engine.crsp.tbill
python -m engine.crsp.factors
python run_crsp_quality.py --all
python run_crsp_backtest.py
python run_crsp_checks.py
```

The last two write the 2005 to 2017 results and the luck checks. The charts come
from `run_crsp_charts.py`, which also needs `pip install matplotlib`.

## Files

The two strategies are in `engine/cross_section.py`, the account is in
`engine/portfolio.py`, and the walk-forward is in `engine/walkforward.py`.
Everything that downloads and cleans CRSP is in `engine/crsp/`.

Every decision and the reason for it is in
[docs/CRSP_BACKTEST_PLAN.md](docs/CRSP_BACKTEST_PLAN.md). Full results are in
[docs/CRSP_FINAL_EXAM.md](docs/CRSP_FINAL_EXAM.md) and
[docs/CRSP_RESULTS.md](docs/CRSP_RESULTS.md), and the data checks are in
[docs/DATA_QUALITY_ALL.md](docs/DATA_QUALITY_ALL.md).

The other `run_*.py` scripts are older experiments on made-up prices or a few
stocks from Yahoo Finance.
