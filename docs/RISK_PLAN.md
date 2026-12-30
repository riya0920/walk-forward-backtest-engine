# Risk plan: how the losses are measured

Written on 2026-12-30, before any of the results below were seen. The report only
measures. It changes no trade and no strategy. 2018 to 2025 is already open, so it is
used here to check the loss estimates, never to adjust them.

## Decisions

| Question | Choice |
|---|---|
| What is a bad day worked out from? | The stocks held now, put through past days (historical simulation) |
| How many past days? | 2 years, 500 trading days |
| How bad is a bad day? | Both: 95% and 99%. Each comes with the expected shortfall |
| A stock with no price on one of those past days? | It gets the S&P 500's move that day |
| How are the crashes replayed? | Both ways: what the account went through, and what the latest stocks would lose |
| Which dates? | All of 2008, and 1 to 31 March 2020 |

## What follows from those answers

Smaller points that were filled in while building:

- The estimate is made at every close, for the next trading day. If trades are waiting
  for the next open, it uses the stocks the account is about to hold.
- With 500 past days, the 95% line is the 25th worst day and the 99% line is the 5th
  worst. The expected shortfall is the average of those 25 or 5 days.
- The estimate counts price moves only. It is compared with the account's real daily
  result, which also has trading costs, the borrowing fee and interest in it.
- A day "goes past the line" when the real loss is bigger than the estimate.
- Two standard tests judge the estimate. The first (Kupiec) asks whether the number of
  days past the line is about right: 5 in 100, or 1 in 100. The second (Christoffersen)
  asks whether those days come in clusters. Under 5% means the estimate failed that test,
  the same 5% line as in the luck checks.
- The expected shortfall is checked by comparing it with the average real loss on the
  days past the line.
- The latest stocks are those held at the close of 31 December 2025. In a replay they are
  bought at the start and kept to the end, with no trades, costs or interest.
- Whatever comes out is reported. Nothing here is changed after seeing the results.
