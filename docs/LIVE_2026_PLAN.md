# Plan: running both strategies on 2026

Written on 2026-12-30, before any 2026 price or result was looked at. The price and
share count sources were tried out first, on 2025 and earlier dates only.

The CRSP data ends in December 2025. This plan carries the two strategies on from there
with free data. The strategies do not change. Every rule in `docs/CRSP_BACKTEST_PLAN.md`
still holds unless this page says otherwise.

## Decisions

| Pipeline step | Question | Choice |
|---|---|---|
| 1. Get prices | Where do 2026 prices come from? | Alpaca is the main source. Yahoo is used to double-check it. |
| 2. Check the data | Alpaca and Yahoo disagree by more than 1% on a day's return | Use Alpaca, keep running, and put the day on a list. I check the list afterwards. If Alpaca was wrong, I enter the right number from the company's announcement and the run is done again. The old number, the new number and the reason are all kept. |
| 3. Pick the top 500 | Which companies are on the list? | It is made again every month, from new prices and new share counts. |
| 3. Pick the top 500 | Where do share counts come from? | The companies' own reports to the SEC. If the SEC's quick lookup has no count, the full report is read. |
| 3. Pick the top 500 | A company that joins the market in 2026 has no CRSP number | Include it, with a temporary number. |
| 5. Trade | How much money does each strategy start with? | A fresh $10 million each, in January 2026 |
| 7. Results | Which months are opened? | January to June 2026, for the two strategies and the second risk estimate |
| 7. Results | What happens to July to December 2026? | Locked. Those months are kept for testing new ideas. |
| 7. Results | What happens to each new month from January 2027? | It is collected and checked, but its results stay locked until I decide to open them. |

## What follows from those answers

Smaller points that were filled in, written down so nothing is hidden.

**Prices**

- The returns include dividends and splits, as CRSP's do. In the 2025 test Alpaca counted
  two special dividends twice, so a dividend that is listed twice is counted once.
- Until the list of disagreements has been checked, the results say "not checked yet".
- Yahoo has no prices for many companies that have left the market. Those days cannot be
  double-checked, and the report says how many there were.
- S&P 500 returns come from SPY, as before, with prices from Alpaca. The Treasury bill
  rate comes from the same Fama-French table as before. If a month has no rate yet, the
  run stops.

**The top-500 list**

- The January 2026 list comes from CRSP's data for 31 December 2025. February is the first
  list made from the free data.
- A share count is used only if the report was filed on or before the day the list is made.
  The newest one filed by then is used. If the shares were split after the count was taken,
  the count is adjusted.
- The size rule is the same: price times shares, with all of a company's common shares
  added together. Only ordinary shares of US companies count, and no real estate trusts.
- Companies that left the market or changed their name during 2026 are looked up by their
  old name or old SEC number. Without that, only the survivors would be on the list.
- If no share count can be found for a company, it is left off and put on the list to check.

**New companies**

- Temporary numbers start at 900001. CRSP's highest number in 2025 was 93436, so the two
  cannot be mixed up. When CRSP's 2026 data is out, the real number is added next to the
  temporary one.
- This is the one exception to the rule that every stock is tracked by its CRSP number.
- Before a company gets a temporary number, its names, tickers and SEC numbers are compared
  with the companies already in the data. If it is unclear whether it is new, it is left off
  and put on the list to check.
- A new company can be bought only once it has enough past prices to be ranked: 5 to 21
  trading days for mean reversion, and 3 to 12 months for momentum.

**Companies that leave**

- A company bought for cash is closed at the price in the deal. If it was bought with
  shares, those shares are valued at the buyer's last price. The cash waits until the next
  trade day, as before.
- If the terms cannot be found, the earlier rules are used: 0% for a company that was bought
  and -100% for one that was removed.
- Every company that leaves is written down with the date, the reason and the return used.

**Results**

- The walk-forward carries on as it was: January-February, March-April and May-June 2026.
  It picks among the same versions in the same way. Nothing is tuned.
- Both strategies are compared with the S&P 500, and mean reversion also with Treasury
  bills, as before.
- Six months is short, so these results are called early, whatever they are.
- Both risk estimates are run on the same six months and shown side by side.
- For locked months, the data check shows only how many problems there were, and the days I
  have to check. It shows no strategy results.
- When CRSP's 2026 data is out, the same months are run again on it. Both results are shown,
  with how close the lists, the returns and the final money were. The first result is kept.
- Only results go online. The prices and the CRSP data stay on my computer.

## Changed before any 2026 price was looked at

| Date | What changed | Why |
|---|---|---|
| 2026-12-30 | A dividend listed twice is counted once only when both entries are identical, or when a dividend paid in shares is also listed as cash. If the same amount is listed once as a regular and once as a special dividend, Alpaca's number is kept and the day goes on the list to check, unless Yahoo confirms it. | The practice run on 2025 showed that the first rule was wrong for Ford, which really paid both. TransDigm had not, and nothing in the list tells the two apart. |

Added while building the price step:

- Each CRSP stock is matched to its Alpaca symbol by price. The closes must be within 0.1%
  of CRSP's on at least 90% of the days in the last month CRSP has. This stops a company
  with several share classes from getting the wrong one.
- Yahoo is used to check a stock only if it agrees with Alpaca, within 0.1%, on at least 90%
  of the days. Yahoo may have given an old symbol to another company.

Added while building the top-500 step, also before any 2026 price was looked at:

- Companies are linked to their SEC number through the CUSIP, an official ID that is in both
  CRSP and Compustat (WRDS). Names are not used. Four numbers were looked up by hand.
- A company is new when CRSP did not know its CUSIP or its symbol and it has no price before
  the year starts. This takes the place of the comparison of names described above, and
  leaves no unclear cases.
- Share counts are looked up for the 800 biggest stocks, the 800 most traded, their other
  share classes, and every new company.
- A share count more than 100 times bigger or smaller than the last good one is not used. The
  last good one stays. In 2024 one company reported 81 trillion shares where it meant 81
  million, and would have come out as the biggest in the country.
- For a new company, only a count from after it started trading is used.

Added while building the strategy step, also before any 2026 price was looked at:

- When a company is bought with shares, they are valued at the buyer's closing price on the
  next trading day, the day the shareholder is paid. For all nine companies on the 2025 lists
  that were bought, this gave the same return as CRSP.
- If a stock's prices stop and there is no record of a buyout or a removal, nothing is
  guessed. The earlier rule is used: after 10 trading days in a row with no price, the holding
  is closed at its last price. The company is named in the output.

Added while connecting the risk estimates, also before any 2026 price was looked at:

- Each risk version is judged on its own kind of result, as `docs/RISK_PLAN.md` says: the
  first with trading costs in it, the second without. The first is also shown without costs,
  so the two can be compared on the same results.
- The results are shown as a total for the six months, not as a yearly rate.
- The Treasury bill table has a rate for every month up to June 2026. Only that was checked,
  not the rates themselves.
- 2026 does not run unless `--open` is added, so it cannot be opened by accident.
- The order when it is opened: first the data and the list of days to check, then the results.

## Known limits

- In the practice run on 2025, the daily returns were within 0.1 percentage points of CRSP's
  on 99.99% of the days. Four days were off by more than 1 point: three spin-offs and one
  dividend counted twice.
- Three of those four were on the list to check. The fourth was not, because Alpaca and Yahoo
  were both wrong by about the same amount. The check cannot find a day like that.
- In the practice run on 2025, 495 to 500 of the 500 companies were the same as on CRSP's
  list each month. The company sizes were within 5% of CRSP's 99% of the time.
- Most of the others were close to number 500. The bigger ones were new companies. A new
  company joins our list only after its first report, usually one to three months after it
  starts trading. CRSP has it at once.
- After a merger, the new share count also comes only with the next report.
- Both strategies were run on 2025 twice, with the free data and with CRSP's, starting with
  $10 million each. Momentum ended at $12.4 million both times. Mean reversion ended at $9.7
  million with the free data and $9.6 million with CRSP's. The walk-forward picked the same
  versions in every window. 2025 had been opened before, so this tests the data, not the
  strategies.
- A few banks report to a bank regulator and not to the SEC. They have no share count here, so
  they are left off and named in the output.
- The rules were written after 2026 had happened. No 2026 prices were looked at, but the news
  that year was not hidden from me.

## Still to decide

- What the dashboard shows, and whether it is public.
- When the monthly run happens.
