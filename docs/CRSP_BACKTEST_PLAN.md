# Plan: two strategies on real CRSP data

Written before any strategy was run on this data, so the choices cannot be bent
to fit the results. A change made after seeing a result must be added here with
its date and reason.

## Agreed (2026-12-29)

| Decision | Choice |
|---|---|
| Portfolio engine | Fix `engine/portfolio.py` itself, not a second copy |
| Stocks to pick from | The monthly top-500 list (`engine/crsp/universe_picker.py`) |
| Strategy 1 | Momentum: long the 50 strongest over the past 12 months, skipping the latest month, in equal amounts, traded monthly |
| Strategy 2 | Mean reversion: long 50 and short 50, traded weekly |
| Account size | A pretend $10 million |
| Must beat | Buying and holding the S&P 500 |
| Walk-forward | Train 36 months, validate 12, skip 1, test 2, then move forward 2 months |
| Final exam | Results for 2018-2025 stay unopened until everything is finished, then run once |

The first test window is March-April 2005 and the last is November-December
2025: 77 windows up to the end of 2017, and 48 in 2018-2025.

## Known before the plan was made

Trading costs were estimated for daily, weekly and monthly trading on 2003-2004
and 2011-2012. Only turnover and cost were looked at, not strategy returns.

## Details agreed one at a time

| Pipeline step | Question | Choice |
|---|---|---|
| 3. Rank the stocks | How far back does momentum look? | Four versions: 3, 6, 9 and 12 months, each skipping the latest month. The walk-forward picks. |
| 3. Rank the stocks | How far back does mean reversion look? | Three versions: 5, 10 and 21 trading days. The walk-forward picks. |
| 4. Build the portfolio | How big are the mean reversion bets? | $5 million long and $5 million short: $100,000 in each of the 100 stocks. |
| 4. Build the portfolio | When is a stock that leaves the top 500 sold? | Test both: (1) sell on the next trade day; (2) wait to see if it returns to the list, then sell if it has not. Compare the profits. Waiting time: 3 months. Only momentum waits; mean reversion always sells on its next weekly trade day. The winner is chosen on results up to 2017, before 2018-2025 is opened. |
| 4. Build the portfolio | A company we hold is bought out: what happens to the cash? | It waits until the next trade day. |
| 5. Trade | A stock has no opening price on the trade day | Skip it and try again at the next day's open. The other trades go ahead. A newer decision replaces one still waiting. |
| 5. Trade | Do trading costs grow with the account? | Yes. Each trade is priced on its real dollar size that day, starting from $10 million. |
| 5. Trade | What does it cost to borrow shares for the short side? | 0.5% a year on the amount shorted. An assumption: CRSP has no borrowing fees. |
| 6. Walk-forward | What makes one version the best? | The highest Sharpe ratio, after trading costs. |
| 6. Walk-forward | How many versions go from training to validation? | The best 2. The one that does better in validation is tested. |
| 7. Compare | Does unused cash earn interest? | Yes, the Treasury bill rate (WRDS, `ff.factors_monthly`, spread over each month's trading days; the daily table is rounded too much to use). Slightly generous: a broker would pay a little less. |
| 7. Compare | What must each strategy beat? | Both: buying and holding the S&P 500, tracked with SPY including dividends. Mean reversion is also compared with Treasury bills. |
| 7. Compare | Do a few huge jumps make all the profit? | Check it. The main result keeps every jump. A second run makes the same trades but counts each flagged jump (task 6) as a 0% day. |

## Decided after seeing results up to 2017

| Date | Question | Choice | Why |
|---|---|---|---|
| 2026-12-29 | Momentum: sell at once, or wait 3 months, when a stock leaves the top 500? | Sell at once | Both were run, as planned: $28.6m against $24.6m. Luck alone gives a gap that big about 47% of the time (5,000 block resamples, average block 20 days), so the results do not prove either is better. Chosen because it is the simpler rule. |
| 2026-12-29 | A stock we hold stops trading and has no price | Give up after 10 trading days in a row with no price: close it at the last known price, for the usual trading cost | A mean reversion bet on Washington Mutual was stuck from 2008 to 2015. It moved the final result by about $5,000. |
| 2026-12-29 | Which known patterns are the results compared with? | The market, small companies, cheap companies and momentum | Asks whether our momentum is only the momentum already known. |
| 2026-12-29 | Change a strategy before 2018-2025 is opened? | No. Both strategies are final as they are | Decided before anything from 2018-2025 was seen. |
| 2026-12-29 | How much money does each strategy start 2018-2025 with? | A fresh $10 million each, in January 2018 | 2018-2025 gets its own result, not mixed with the years already seen. Versions are still chosen by the same walk-forward. |
| 2026-12-29 | Run a separate test with pretend money on new prices? | No | The backtest already uses a pretend $10 million. |

## Why each strategy should make money

Written on 2026-12-29, after the results up to 2017 were seen and before 2018-2025
was opened.

- **Momentum:** people react slowly. Good news takes time to reach the price.
- **Mean reversion:** people overreact. Bad news makes them sell too much, the price
  falls too far, and then it recovers.

## What follows from those answers

Not separate choices, but written down so nothing is hidden:

- Momentum decides at the last close of each month, mean reversion at the last
  close of each week. Both trade at the next open, from the list for the month
  of that open.
- "3 months back, skipping the latest" at the end of June means end of March to
  end of May.
- Every trade day sets the holdings back to equal amounts. A momentum stock that
  is waiting to return to the list keeps its place among the 50.
- The Sharpe ratio is measured on daily returns above the Treasury bill rate.
- Each version is scored on its own account, which starts with $10 million in
  February 2001.
- The tests are one continuous account that starts with $10 million in March
  2005 and switches version when the walk-forward does, paying for the switch.
- Volume is each stock's average daily dollar volume over the past 60 trading days.
