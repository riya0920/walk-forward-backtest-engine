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

# Second version: adjusted for recent weeks

Written on 2026-12-30, after the results of the first version were seen
(`docs/CRSP_RISK.md`). The first version was too low, mostly after rough weeks. The first
version and its results stay as they are. This one is a new idea, so it is tested only
on days nobody has looked at yet.

| Question | Choice |
|---|---|
| How is it fixed? | Keep the 2 years, and adjust for how rough recent days were |
| Which days count as recent? | The newest count most: each day has 94% of the weight of the day after it |
| Trading costs? | Left out of both sides: the estimate, and the result it is compared with |
| Which years test it? | Only 2026 and later. It is not run on 2005 to 2025 |

94% is the number JPMorgan's RiskMetrics made well known. It was not chosen by trying
values on this data.

What follows from those answers:

- Today's stocks are put through the past 500 days, as before. The usual size of a day is
  the square root of the average squared result. The recent size is the same with the 94%
  weights. The estimate is multiplied by recent size / usual size, and so is the expected
  shortfall.
- The result it is compared with has that day's trading costs added back. The borrowing fee
  and interest stay in: they are very small on a single day.
- The two tests and the 5% line are the same as for the first version, which is run on the
  same 2026 days for comparison.
- One year has only 2 or 3 days past the 99% line even when an estimate is right. So a
  2026 result is called early, whatever it is.
- The code stops if it is asked for a day before 2026.
