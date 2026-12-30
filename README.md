# Walk-Forward Backtesting Engine

This project tests two trading strategies on 26 years of real US stock data and
asks one question: **do they beat simply buying the S&P 500, or is it luck?**

**The answer: no skill found.** Momentum made more money than the S&P 500 in the
final test, but luck does that well 40% of the time. Mean reversion only matched
Treasury bills.

## Results

Each strategy starts with a pretend $10 million. All results are after trading
costs, and only count months that were not used to choose the version.

**Final exam: January 2018 to December 2025.** These years stayed closed until
the rules were final, then were opened once.

| | $10 million became | Per year | Sharpe | Worst fall |
|---|---:|---:|---:|---:|
| Momentum | $32.4m | 15.9% | 0.59 | -37% |
| S&P 500, buy and hold | $28.9m | 14.2% | 0.65 | -34% |
| Mean reversion | $12.2m | 2.6% | 0.07 | -24% |
| Treasury bills | $12.2m | 2.5% | | |

**Before that: March 2005 to December 2017.**

| | $10 million became | Per year | Sharpe | Worst fall |
|---|---:|---:|---:|---:|
| Momentum | $28.6m | 8.5% | 0.42 | -61% |
| S&P 500, buy and hold | $28.7m | 8.6% | 0.47 | -55% |
| Mean reversion | $11.6m | 1.2% | 0.05 | -35% |
| Treasury bills | $11.6m | 1.2% | | |

The Sharpe ratio is the return above Treasury bills compared with the ups and
downs. Higher is better. The S&P 500 is tracked with the fund SPY, dividends
included.

## The two strategies

Both pick from the 500 largest US companies, listed again every month.

| | Momentum | Mean reversion |
|---|---|---|
| The idea | People react slowly, so good news takes time to reach the price | People overreact, so a price falls too far and then recovers |
| Buys | The 50 stocks that rose most | The 50 stocks that fell most |
| Bets against | Nothing | The 50 stocks that rose most |
| Looks back | 3, 6, 9 or 12 months, skipping the latest month | 5, 10 or 21 trading days |
| Trades | Monthly | Weekly |

## How it works

1. **Get the data.** Daily prices for every US stock from CRSP, 2000 to 2025,
   including companies that later failed or were bought.
2. **Clean it.** Missing prices, splits, dividends, big jumps and companies that
   disappeared. All 12 quality checks pass on 49.9 million rows.
3. **List the 500 largest companies** each month, using only what was known then.
4. **Rank them** with each strategy's rule.
5. **Trade at the next morning's open,** and pay a cost that grows with the size
   of the trade.
6. **Walk forward.** Train on 36 months and keep the best 2 versions. Check those
   on the next 12 months and pick one. Skip a month, then test on the next 2.
   Move forward 2 months and repeat.
7. **Compare** with the S&P 500 and Treasury bills, and check for luck.

## Skill or luck?

The daily lead over the S&P 500 or Treasury bills is shuffled 5,000 times in a
world where the strategy has no advantage. Then we count how often chance does as
well as the real result. Under 5% would suggest skill.

| Chance does this well | 2005-2017 | 2018-2025 |
|---|---:|---:|
| Momentum against the S&P 500 | 52% | 40% |
| Mean reversion against the S&P 500 | 92% | 96% |
| Mean reversion against Treasury bills | 48% | 49% |

More checks on 2005-2017 agree:

- **Reality Check:** 11 versions were tried. Chance makes the best of them look
  this good against the S&P 500 77% of the time.
- **Deflated Sharpe:** the best Sharpe was 0.45, and chance alone would give
  about 0.45.
- **Known patterns:** the market, small companies, cheap companies and momentum
  explain 84% of our momentum's ups and downs. Nothing was left over as profit.

## Can the numbers be trusted?

- **It does not see the future.** Replacing every price after a chosen date with
  garbage changes nothing before that date.
- **It was worked out twice.** Both final exam results, and mean reversion for
  2005-2017, were rebuilt from the raw files without the engine's code, using the
  same monthly lists of 500 stocks. They match. `run_crsp_checks.py` repeats this
  for 2005-2017.
- **The rules came first.** They were saved in this repo before 2018-2025 was opened.
- **298 tests** cover the engine, on small made-up tables, so they run without CRSP.

## Limits

- Trading costs are estimates, and the 0.5% a year fee for betting against a
  stock is an assumption. Taxes are not included.
- CRSP data is used as downloaded, with any later corrections already in it.
- Two rules were settled after seeing results up to 2017, but before 2018-2025:
  when momentum sells a stock that leaves the top 500, and when to give up on a
  stock that stops trading.
- 2018-2025 is no longer unseen. A changed strategy needs data from 2026 on.
- Eight years is too short to tell a small skill from luck.

## Run it

The tests need no data:

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

The results need a WRDS account with CRSP. **CRSP data is licensed, so none of it
is in this repo.** Use Python 3.12 and a saved WRDS login:

```bash
pip install -r requirements.txt -r requirements-crsp.txt
python -m engine.crsp.loader --all     # download the stock data
python -m engine.crsp.tbill            # download the Treasury bill rate
python -m engine.crsp.factors          # download the known patterns
python run_crsp_quality.py --all       # clean it and check it
python run_crsp_backtest.py            # results for 2005-2017
python run_crsp_checks.py              # skill or luck, 2005-2017
```

The final exam (`run_crsp_backtest.py --final-exam`) refuses to run again once its
result file exists.

## Where things are

| | |
|---|---|
| [docs/CRSP_BACKTEST_PLAN.md](docs/CRSP_BACKTEST_PLAN.md) | Every decision, and why |
| [docs/CRSP_FINAL_EXAM.md](docs/CRSP_FINAL_EXAM.md) | Full results, 2018-2025 |
| [docs/CRSP_RESULTS.md](docs/CRSP_RESULTS.md) | Full results, 2005-2017 |
| [docs/CRSP_CHECKS.md](docs/CRSP_CHECKS.md) | Skill or luck, 2005-2017 |
| [docs/DATA_QUALITY_ALL.md](docs/DATA_QUALITY_ALL.md) | The data quality report |
| [docs/BIAS_AUDIT.md](docs/BIAS_AUDIT.md) | Ways a backtest can fool you, and what guards against each |
| `engine/crsp/` | Download, clean and check the CRSP data |
| `engine/cross_section.py` | The two strategies |
| `engine/portfolio.py` | The account: trades, costs, fees and interest |
| `engine/walkforward.py` | The walk-forward |

The other `run_*.py` scripts are earlier experiments on made-up prices or a few
stocks from Yahoo Finance.
