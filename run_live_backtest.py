"""Both strategies on the free year from run_live.py, with a fresh $10 million each.

    python run_live_backtest.py --year 2025     # practice, next to the same months on CRSP

The strategies, costs and walk-forward are the ones in docs/CRSP_BACKTEST_PLAN.md. CRSP is
used up to the last day of the year before, the free data from then on. Daily returns are
saved under data/live/, which git ignores.
"""
from __future__ import annotations

import argparse
import gc
import time

import pandas as pd

from engine import walkforward as wf
from engine.cross_section import Past, momentum_versions, reversal_versions
from engine.crsp import settings
from engine.crsp.market import load_market
from engine.live.market import join
from run_crsp_backtest import describe, table
from run_live import LIVE_DIR, SPY, STORE, save

STRATEGIES = {"Momentum": momentum_versions, "Mean reversion": reversal_versions}


def run(market, year: int, say) -> dict:
    past, out = Past(market), {}
    for name, versions in STRATEGIES.items():
        out[name] = wf.walk_forward(market, versions(), past=past, first_test=f"{year}-01")
        say(f"  {name} done")
    span = out["Momentum"].choices["test_from"].iloc[0], out["Momentum"].choices["test_to"].iloc[-1]
    out["S&P 500 (SPY)"] = wf.buy_and_hold_spy(market, *span)
    return out


def results(runs: dict, cash) -> list[dict]:
    return [describe(name, r.test if hasattr(r, "test") else r, cash) for name, r in runs.items()]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--year", type=int, required=True, choices=[2025])
    a = p.parse_args(argv)
    t0, folder = time.time(), LIVE_DIR / str(a.year)
    say = lambda text: print(f"[{time.time() - t0:4.0f}s] {text}", flush=True)

    prices, lists, gone = (pd.read_pickle(folder / f"{n}.pkl") for n in ("prices", "lists", "leavers"))
    waiting = pd.read_csv(folder / "check_list.csv")["right_pct"].isna().sum()
    first = prices["date"].min()
    spy = prices[prices["symbol"].eq(SPY)]
    market = join(prices.dropna(subset=["permno"]), gone, lists, spy, STORE, first)
    say(f"free data: {market.close.shape[1]:,} stocks to {market.calendar[-1].date()}")
    free = run(market, a.year, say)
    cash = market.cash_rate
    text = [f"\nFree data, {'not checked yet: ' + str(waiting) + ' days waiting' if waiting else 'checked'}",
            table(results(free, cash))]
    del market
    gc.collect()

    crsp = load_market(final_exam=True)
    say("CRSP data loaded")
    real = run(crsp, a.year, say)
    text += ["\nCRSP data, the same months", table(results(real, crsp.cash_rate))]
    for name in STRATEGIES:
        x, y = free[name].test.returns, real[name].test.returns
        same = (free[name].choices["chosen"].to_numpy() == real[name].choices["chosen"].to_numpy()).sum()
        text.append(f"{name}: the same version chosen in {same} of {len(real[name].choices)} windows, "
                    f"daily returns move together {x.corr(y):.4f}, biggest gap on a day {(x - y).abs().max():.2%}")
    save(folder / "backtest.pkl", {k: {n: (r.test if hasattr(r, "test") else r).returns for n, r in runs.items()}
                                   for k, runs in (("free", free), ("crsp", real))})
    say("done")
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
