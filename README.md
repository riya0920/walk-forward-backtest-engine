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
bought. Leaving those out can change the results, and I measured by how much
further down.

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

## What if I had only used companies that survived?

Many of the 500 companies on my list in March 2005 are gone now. Only 288 of them
were still trading at the end of 2025. If you build a backtest from companies that
exist today, you leave the others out without noticing, and nobody in 2005 could
have known which ones would last.

I made that mistake on purpose to see how much it changes. I ran everything again
with only the companies still trading at the end of 2025, and filled the empty
places with the next largest ones. From 2005 to 2017, holding all 500 in equal
amounts looked 1.3% a year better than it really was. Some of that can come from
the replacements being smaller companies.

Momentum looked 1.6% a year better, but a gap that size could be chance. Mean
reversion looked 2.6% a year worse, because its bets against stocks lost more. For
2018 to 2025 the gaps were small and could all be chance. The full tables are in
[docs/CRSP_SURVIVORS.md](docs/CRSP_SURVIVORS.md).

## How much could it lose in a day?

I took the stocks each strategy held at the end of 2025 and put them through the
500 trading days before that. For a $10 million account:

| | Loss should stay under this 95 days in 100 | And under this 99 days in 100 | Average loss on the days past the 99 line |
|---|---:|---:|---:|
| Momentum | $297,000 | $546,000 | $718,000 |
| Mean reversion | $106,000 | $173,000 | $217,000 |

The first two columns are called value at risk, and the last one is expected
shortfall.

Then I made the same estimate for every day from 2005 to 2025 and compared it with
what happened next. The estimates were too low. Momentum lost more than its 95%
number on 363 days, when about 262 were expected. Mean reversion did on 418. Those
days also came close together, partly because the estimate counts a calm day from
two years ago as much as yesterday and is slow to notice when things get rough.

I wrote a second version that gives recent days more weight. It hasn't been tested
yet. I had already seen where the first one failed, so checking it on the same years
wouldn't prove much. It will only be tested on data from 2026 on.

I also looked at two crashes. In 2008 momentum lost 43.9%, more than the S&P 500's
36.8%, while mean reversion gained 28.2%. In March 2020 momentum lost 15.9%, the
S&P 500 lost 12.5% and mean reversion lost 3.0%. Everything is in
[docs/CRSP_RISK.md](docs/CRSP_RISK.md), and the rules I set first are in
[docs/RISK_PLAN.md](docs/RISK_PLAN.md).

## What to keep in mind

Trading costs are estimated, and so is the 0.5% a year for borrowing shares to
bet against. Taxes aren't included. The loss estimates are for a single day, so
several bad days in a row can cost much more. CRSP sometimes fixes old data
later, and I used the fixed version.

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

The last two write the 2005 to 2017 results and the luck checks. The survivor and
risk reports come from `run_crsp_survivors.py` and `run_crsp_risk.py`, which run in
steps listed at the top of each file. The charts come from `run_crsp_charts.py`,
which also needs `pip install matplotlib`.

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
