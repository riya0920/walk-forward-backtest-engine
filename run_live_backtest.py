"""Both strategies on the free data from run_live.py, with a fresh $10 million each.

    python run_live_backtest.py --year 2025           # practice, next to the same months on CRSP
    python run_live_backtest.py --year 2026 --open    # opens January to June 2026

The strategies, costs and walk-forward are the ones in docs/CRSP_BACKTEST_PLAN.md. CRSP is
used up to the last day of the year before, the free data from then on. Daily returns stay
under data/live/, which git ignores. The page with the 2026 results, summary numbers only,
is docs/LIVE_2026_RESULTS.md; the practice page stays under data/live/.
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
from engine.live import report
from engine.live.market import join
from run_crsp_backtest import DOCS
from run_live import LIVE_DIR, SPY, STORE, YEARS, must_be_opened, save

STRATEGIES = {"Momentum": momentum_versions(), "Mean reversion": reversal_versions()}


def run(market, past, year: int, say) -> dict:
    out = {}
    for name, versions in STRATEGIES.items():
        out[name] = wf.walk_forward(market, versions, past=past, first_test=f"{year}-01")
        say(f"  {name} done")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--year", type=int, required=True, choices=YEARS)
    p.add_argument("--open", action="store_true", help="needed for 2026: shows results nobody has seen")
    a = p.parse_args(argv)
    must_be_opened(p, a.year, a.open)
    t0, folder = time.time(), LIVE_DIR / str(a.year)
    say = lambda text: print(f"[{time.time() - t0:4.0f}s] {text}", flush=True)
    practice = (STORE / f"universe/universe_{a.year}.parquet").exists()        # CRSP has this year too

    prices, lists, gone, new = (pd.read_pickle(folder / f"{n}.pkl") for n in
                                ("prices", "lists", "leavers", "new_companies"))
    answers = pd.read_csv(folder / "check_list.csv", dtype={"right_pct": "string"})["right_pct"]
    waiting, changed = int(answers.isna().sum()), int(answers.dropna().str.strip().str.lower().ne("ok").sum())
    spy = prices[prices["symbol"].eq(SPY)]
    market = join(prices.dropna(subset=["permno"]), gone, lists, spy, STORE, prices["date"].min(), folder)
    say(f"free data: {market.close.shape[1]:,} stocks to {market.calendar[-1].date()}")
    past = Past(market)
    free = run(market, past, a.year, say)
    risk = {k: report.risk_days(market, past, r, STRATEGIES[k]) for k, r in free.items()}
    say("loss estimates done")
    months = free["Momentum"].choices["test_from"].iloc[0], free["Momentum"].choices["test_to"].iloc[-1]
    cash, held_spy = market.cash_rate, wf.buy_and_hold_spy(market, *months)
    bills = wf.in_months(cash, tuple(pd.Period(m, "M") for m in months))
    text = report.page(f"{'Practice' if practice else 'Early results'} on free data, {months[0]} to {months[1]}",
                       free, held_spy, bills, cash, risk, gone, lists, new, waiting, changed, practice)
    out = folder / "practice.md" if practice else DOCS / f"LIVE_{a.year}_RESULTS.md"
    out.write_text(text, encoding="utf-8", newline="\n")
    save(folder / "backtest.pkl", {"free": {k: r.test.returns for k, r in free.items()}, "risk": risk})
    say(f"wrote {out.name}")
    print(text)

    if practice:
        del market, past
        gc.collect()
        crsp = load_market(final_exam=True)
        say("CRSP data loaded")
        real = run(crsp, Past(crsp), a.year, say)
        print("\nThe same months on CRSP data\n\n" + report.table(
            [report.total(k, r.test.returns, crsp.cash_rate, r.test.costs_paid) for k, r in real.items()]))
        for name, r in real.items():
            x, y = free[name].test.returns, r.test.returns
            same = (free[name].choices["chosen"].to_numpy() == r.choices["chosen"].to_numpy()).sum()
            print(f"{name}: the same version chosen in {same} of {len(r.choices)} windows, "
                  f"daily returns move together {x.corr(y):.4f}, biggest gap on a day {(x - y).abs().max():.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
