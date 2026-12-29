# ML-2: Walk-Forward Backtesting Engine

Engine, self-deception defences, a universe with delistings,
portfolio backtesting, capacity analysis, **real market data**, the **full
deflated Sharpe**, **White's Reality Check and Hansen's SPA** on a stationary
bootstrap, a **risk model** (name/sector/gross/net limits, sector neutrality,
per-name borrow costs), **multi-day execution scheduling**, a **per-fill
blotter and tearsheet**, and an **independent cross-check against vectorbt**
that found three defects in this engine. **283 tests.**

**There is no strategy claim in this repo.** The strategies are test cargo. The
default series is a synthetic random walk with no signal in it by construction --
better engine test data than real prices, because anything that looks good on it
is a bug. `run_real.py` then runs the identical harness on real SPY/AAPL/MSFT
data, because a leak detector calibrated only on synthetic data proves nothing
about the data you care about.

```bash
python run_audit.py            # bias audit, walk-forward, multiple testing
python run_survivorship.py     # delisting bias + capacity curve
python run_crsp_backtest.py    # two strategies on real CRSP data, walk-forward
python run_real.py             # the same engine on real yfinance prices
python run_reality_check.py    # White's Reality Check + Hansen's SPA
python run_vectorbt_check.py   # cross-check the arithmetic against vectorbt
python run_risk_execution.py   # limits, neutrality, borrow, multi-day schedule
python run_tearsheet.py        # docs/TEARSHEET.md + data/blotter.csv
python -m pytest tests -q      # 283 tests
```

## What is built

- **Structural look-ahead prevention** (`engine/data.py`). `PointInTimeView` has
  no method that returns rows after the cursor. Not a convention; there is no
  API for it. The single deliberate hole, `_unsafe_full_frame()`, exists so the
  leak test can plant a leak, and its name is its documentation.
- **`t → t+1` fill discipline** enforced by the loop, not by the strategy.
- **Planted-leak test** (`tests/test_leak_guard.py`): a future-peeking strategy
  must produce an impossible Sharpe, *and* the honest strategies must not trip
  the same threshold.
- **Walk-forward optimisation** with in-sample and out-of-sample both reported.
- **Multiple-testing counter**: every variant counted including losers, compared
  against E[max Sharpe] under the null (Bailey & López de Prado, simple form),
  the **full deflated Sharpe** with skew and kurtosis, and the two bootstrap
  tests that use the actual joint return matrix instead of a trial count,
  **White's Reality Check** and **Hansen's SPA**, both on a stationary bootstrap
  (Politis & Romano) so serial dependence and cross-strategy correlation survive
  the resample.
- **Risk model** (`engine/risk.py`): per-name, per-sector, gross and net limits
  applied in a declared order, sector neutralisation, and borrow charged on
  short notional at a **per-name** rate.
- **Multi-day execution scheduling** (`engine/execution.py`): how many days a trade
  needs when it is too big for one.
- **Per-fill blotter and tearsheet** (`engine/tearsheet.py`), with a
  reconciliation section asserting the headline turnover and costs reassemble
  from the fills.
- **Cost model** inside the return series, with a 0/5/10/20bps sensitivity table.
- **Metrics**: Sharpe (method stated), Sortino, max drawdown + duration,
  turnover, benchmark-relative vs buy-and-hold.
- [docs/BIAS_AUDIT.md](docs/BIAS_AUDIT.md): one row per bias, including the two
  rows that say **NOT DEFENDED**.

## Three bugs this build actually caught

1. **Costs were charged to equity but left out of the return series**, so Sharpe
   was identical at 0bps and 20bps while total return fell: every risk-adjusted
   metric was describing a portfolio nobody holds. Fixed; Sharpe now goes
   0.44 → 0.36 → 0.28 → 0.12 across the cost ladder.
2. **The significance test used the wrong sample length**: a 100-bar OOS Sharpe
   benchmarked against a 1,500-bar standard error, shrinking the SE ~4× and
   turning search noise into a "significant" result. Fixed; the verdict flipped
   to *indistinguishable from search noise*, which is the correct answer on a
   random walk.

3. **The portfolio engine threw away every overnight move.** It counted each day
   from open to close only. On generated prices that is nearly invisible. On real
   ones, $1 spread equally over the 500 largest US companies from 2000 to 2025
   came to $1.52 instead of $10.22, before costs. The single-stock engine had the
   same bug and was fixed first. Holdings now carry the night, drift between
   rebalances, and pay the cost of leaving a delisted name.

## Bug I found: the out-of-sample window was mostly warm-up

**What it was.** `walk_forward` backtested each 100-bar test window as a
stand-alone series. The engine's default 60-bar warm-up then left the first 60
test bars untraded, the last bar could not fill, and the strategy could not read
the training prices just before the window, even though those prices are in the
past and legal to use. At most **39 of 100** "out-of-sample" bars were traded. Lookback 90
was chosen in 3 windows and traded on **0, 0 and 2** of their days, so its
"OOS Sharpe 0.00" rows were not results. The best OOS Sharpe came from 17 traded
days, and the deflated Sharpe's excess kurtosis of 8.15 came from the padding
zeros, not from the returns (−1.09 on the traded days alone).

**How I found it.** Walking through `run_audit.py` line by line:
`evaluate(te, family(best_p))` passed only the test bars, with the default
`warmup=60`. Counting the non-zero returns per window confirmed it. It is not a
look-ahead leak (it used *less* past data, never future data), so the leak
tests could not see it.

**The fix.** `out_of_sample()` runs the strategy over train + test so it can read
the training history, scores only the test bars (`Result.window()`), and every
one of the 100 test bars is now traded. `tests/test_walk_forward.py` pins it: an
always-long strategy must earn the test window's full price move, and a strategy
that needs 300 bars of history must trade from the first test bar. Both fail on
the old code.

| `python run_audit.py` | before | after |
|---|---|---|
| momentum mean IS → OOS Sharpe | 1.14 → 0.45 | 1.14 → **0.37** |
| mean reversion mean IS → OOS Sharpe | 0.18 → −0.07 | 0.18 → **−0.43** |
| best OOS Sharpe (147 variants) | 2.29 | **3.18** |
| E[max Sharpe] under the null | 4.23 | 4.23 |
| deflated Sharpe (excess kurtosis) | 0.089 (8.15) | **0.262 (1.58)** |
| verdict | noise | **still noise** |

The verdict did not move: the best of 147 tries is still below what the search
manufactures on a random walk. Individual windows moved a lot (momentum's
2022-06-14 window went −1.30 → +1.51), which is its own lesson about 100-day
Sharpes.

## Results on real CRSP data (`python run_crsp_backtest.py`)

Two strategies on the 500 largest US companies, chosen again each month from
CRSP data that still contains the companies that later failed or were bought.
Walk-forward: train 36 months, validate 12, skip 1, test 2. Test months only,
March 2005 to December 2017, after costs:

| | $10m became | a year | Sharpe | worst fall |
|---|---:|---:|---:|---:|
| Momentum | $28.6m | +8.5% | 0.42 | −61% |
| Mean reversion | $11.6m | +1.2% | 0.05 | −35% |
| S&P 500 (SPY), buy and hold | $28.7m | +8.6% | 0.47 | −55% |
| Treasury bills | $11.6m | +1.2% | | |

**Neither strategy beat buying and holding the S&P 500.** Trading costs are
estimates, not actual fees. 2018-2025 has not been opened: it is kept for one
final test. Every rule and the reason for it is in
[docs/CRSP_BACKTEST_PLAN.md](docs/CRSP_BACKTEST_PLAN.md), the full results in
[docs/CRSP_RESULTS.md](docs/CRSP_RESULTS.md). CRSP data is licensed, so none of
it is in this repo.

## The independent cross-check, and the three defects it found

Every other number in this repo comes from code I wrote, checked by tests I also
wrote. That is a closed loop: a consistent error appears in both and nothing ever
disagrees. `run_vectorbt_check.py` hands the **same return series** to vectorbt
and compares definition by definition.

| metric | this engine | vectorbt | |
|---|---|---|---|
| Sharpe (annualised) | 0.43955261 | 0.43955261 | match to 5e-16 |
| max drawdown | −0.22425170 | −0.22425170 | exact |
| Sortino | 0.64086894 | 0.64086894 | exact **after a fix** |
| total return | 0.33227938 | 0.33227938 | exact |

**1. The year is a convention worth 20% of the headline.** vectorbt annualises a
daily series with 365 *calendar* days by default and reports Sharpe 0.5290; this
engine uses 252 *trading* days and reports 0.4396. The ratio is exactly
√(365/252). Neither is wrong. Quoting either without saying which is.

**2. This engine's Sortino was the wrong statistic.** It divided by
`r[r < 0].std()`: the dispersion of losing returns about *their own mean*, over
the losing subset only. Sortino divides by the second lower partial moment over
**all** periods. That was 0.554 against vectorbt's 0.641, and the 13% gap is not
the interesting part: the old denominator goes to **zero** when every loss is the
same size, so a strategy losing exactly 1% on every down day scored an *infinite*
Sortino.

**3. `total_return` was measured against the wrong base.** It divided by
`equity.iloc[0]`, which is an end-of-bar value and therefore already contains the
first bar's return. At the default 60-bar warmup that value *is* the starting
capital and the bug is invisible; at `warmup=0` it silently discarded a −2.46%
first bar and turned a 134.07% hold into 139.97%. A bug that only appears at a
non-default argument is still a bug, and it is exactly the kind a self-written
test does not find.

## Reality Check vs SPA: the p-value that depends on your filing habits

`run_reality_check.py` runs both bootstrap tests over all 17 variants at once.
Against buy-and-hold both land near p = 0.99, correct, and uninformative, since
on a drifting random walk nothing beats holding it. Against **cash**, where the
tests can discriminate:

| candidate set | K | RC p | SPA p | columns SPA nulled |
|---|---|---|---|---|
| real variants only | 17 | **0.0510** | 0.0800 | 0 |
| + 5 discarded | 22 | 0.1550 | 0.0800 | 5 |
| + 10 discarded | 27 | 0.2490 | 0.0800 | 10 |
| + 20 discarded | 37 | 0.4110 | 0.0800 | 20 |
| + 30 discarded | 47 | **0.5450** | 0.0800 | 30 |

Nothing about the strategy changed between rows, only how many losers stayed in
the spreadsheet. RC crosses its own 5% line between rows one and two and drifts
an order of magnitude by the last, because it maximises over every column
including the hopeless ones. SPA does not move at all.

Read that in both directions: **RC punishes a researcher who reports every
variant tried and rewards one who quietly deletes the bad ones first.** That
incentive is backwards, and it is why Hansen wrote SPA.

## How many days a big trade takes

A trade can be too big to finish in one day. `run_risk_execution.py` says how
many days it needs:

| AUM | leg notional | min days to execute | verdict |
|---|---|---|---|
| $10m | $1m | 1 | OK |
| $100m | $10m | 10 | OK |
| $500m | $50m | 50 | OK |
| $1bn | $100m | **100** | does not fit |

At $1bn, one rebalance leg needs
100 trading days at a 20% participation cap, longer than the strategy's own
holding period, so the position can never finish being built.

**And the optimal schedule is a preference, not a measurement.** A first draft of
`engine/execution.py` added impact (a cost, in bps paid) to timing risk (a
standard deviation, in bps of dispersion) and announced an interior minimum.
There was no interior minimum; adding a cost to a standard deviation is not an
operation. With the risk price λ made explicit:

| λ | optimal days | shape |
|---|---|---|
| 0.00 | 60 | slowest allowed |
| 0.05 | 60 | slowest allowed |
| **0.10** | **48** | **interior** |
| 0.20 | 25 | fastest allowed |
| 1.00 | 25 | fastest allowed |

The interior optimum that execution papers draw exists only inside a narrow band
of λ, and nothing in the price data tells you where in that band you sit.

## The blotter

`run_tearsheet.py` writes `docs/TEARSHEET.md`, `data/blotter.csv` (one row per
fill: decision bar, print bar, side, price, cost, equity) and
`data/round_trips.csv`. The tearsheet's last section reconciles
`sum(blotter.traded)` against reported turnover and `sum(blotter.cost)` against
reported costs; both residuals are 0.00e+00 and a test pins it. A backtest whose
headline turnover cannot be reassembled from its own fills has a headline nobody
can audit. The blotter doubles as a look-ahead check: every fill must be dated
strictly after the bar that decided it, and that is a test too.

Round trips are reported separately from fills (61 vs 123), because a "trade" in
a P&L conversation is a round trip and counting fills doubles it.

## What is NOT built

1. ~~**A survivorship-free REAL universe.**~~ **DONE**: `run_crsp_backtest.py`
   uses CRSP, which keeps companies after they fail or are bought, with their
   delisting returns. `run_real.py` still uses yfinance, which returns only
   currently-listed tickers, so that sample stays survivorship-biased.
2. ~~**Intraday execution.**~~ **DONE**: `engine/intraday.py` schedules within
   the day on a volume curve MEASURED from 37,384 real 5-minute bars rather than
   an assumed U-shape (assuming the curve makes the conclusion a property of the
   assumption). 12.6x between the busiest and quietest bucket; a nominal 5% TWAP
   participates at 9.2% in the midday trough and costs 10.0% more impact than
   VWAP, identically at every order size, which is a check, not a coincidence,
   since the ratio cancels order size under a square-root law.

   It also refuted its own first claim: VWAP came out *less* deferred than TWAP,
   because a U is not a ramp and the open auction offsets the close.

   Still no venue routing, no limit-order model, no adverse-selection term, and
   no spread. See `docs/INTRADAY.md`.
3. ~~**A risk model estimated from data.**~~ **DONE**: `engine/risk_model.py`
   estimates a Ledoit-Wolf shrunk covariance from returns and reports ex-ante
   volatility, parametric VaR (labelled parametric, because it understates a fat
   tail), risk contributions that sum to one, and a diversification ratio.
   `run_risk_model.py` puts two books side by side that the *mandate* reports as
   identical: same gross, same net, four names each, and book B carries 21%
   more volatility. Still no factor model: decomposing risk into market, size,
   value and momentum needs factor returns this repo does not have.
   See `docs/RISK_MODEL.md`.
4. **Point-in-time correctness of the inputs themselves**: still NOT DEFENDED.
   The universe is PIT, but a real one needs vendor snapshots of a restated
   fundamentals history, which is a data-sourcing problem this repo does not solve.
5. **Plots.** The tearsheet is deliberately text: an equity-curve PNG carries the
   least information per pixel of anything in a tearsheet and cannot be diffed in
   a pull request. The monthly return table carries the same information and
   survives CI output. This is a choice, not a gap, and it is listed here so it
   is not mistaken for one.

## Spec coverage

What the original brief asked for, and whether it is in this project:

| Asked for | In this project? |
|---|---|
| Build the backtesting engine yourself, with strict timing so it can never peek at the future | Yes - the data access refuses future rows by design, not by discipline |
| Prove the no-peeking guard works by planting a cheating signal and showing it gets caught | Yes |
| Handle survivorship bias by using a stock universe that includes delisted companies | Yes |
| Avoid overfitting with rolling train/test windows, and report the honest drop from in-sample to out-of-sample | Yes |
| Count every strategy you tried and correct for it (deflated Sharpe / reality check) | Yes |
| Model real trading costs - commission, spread, slippage - and show results with and without them | Yes |
| Report the standard metrics (Sharpe, Sortino, drawdown, turnover) against buy-and-hold | Yes |
| Run on real market prices, not only test data | Yes (`run_crsp_backtest.py` on CRSP, `run_real.py` on real SPY/AAPL/MSFT; the synthetic series is deliberate test cargo) |
