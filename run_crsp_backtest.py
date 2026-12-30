"""Momentum and mean reversion on real CRSP data, walk-forward.

    python run_crsp_backtest.py                 # test months up to 2017
    python run_crsp_backtest.py --rehearse 2014 # practise the final exam on 2014-2017
    python run_crsp_backtest.py --final-exam    # opens 2018-2025. Once, at the end.

The rules and every choice behind them are in docs/CRSP_BACKTEST_PLAN.md. Needs
the cleaned data (run_crsp_quality.py --all) and the Treasury bill rate
(python -m engine.crsp.tbill). Writes docs/CRSP_RESULTS.md: summary numbers only,
no CRSP rows. The final exam is a new account with $10 million in January 2018,
written to docs/CRSP_FINAL_EXAM.md; it will not run again once that file exists.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from engine import walkforward as wf
from engine.cross_section import Past, momentum_versions, reversal_versions
from engine.crsp import settings
from engine.crsp.market import load_market
from engine.portfolio import TRADING_DAYS
from run_crsp_checks import luck, t_stat

DOCS = Path(__file__).resolve().parent / "docs"


def describe(name: str, r, cash) -> dict:
    growth = (1 + r.returns).cumprod()
    years = len(r.returns) / TRADING_DAYS
    top = growth.cummax().clip(lower=1.0)
    return {"": name, "$10m became": f"${settings.ACCOUNT_USD * growth.iloc[-1] / 1e6:,.1f}m",
            "a year": f"{growth.iloc[-1] ** (1 / years) - 1:+.1%}",
            "Sharpe": f"{wf.sharpe(r.returns, cash):.2f}",
            "worst fall": f"{(growth / top - 1).min():.0%}",
            "trading cost a year": f"{r.costs_paid / years:.1%}"}


def table(rows: list[dict]) -> str:
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] + ["---:"] * (len(cols) - 1)) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--final-exam", action="store_true",
                   help="open 2018-2025; do this once, when everything is finished")
    p.add_argument("--rehearse", type=int, metavar="YEAR",
                   help="the final exam's steps on years already open, from YEAR; writes no file")
    a = p.parse_args(argv)
    t0 = time.time()
    say = lambda text: print(f"[{time.time() - t0:4.0f}s] {text}", flush=True)

    exam = a.final_exam or a.rehearse is not None
    if a.final_exam:
        if a.rehearse is not None:
            p.error("choose the rehearsal or the final exam, not both")
        out, title, opened = DOCS / "CRSP_FINAL_EXAM.md", "Final exam on real CRSP data", "**Opened once.**"
        first = settings.LAST_OPEN_YEAR + 1
        if out.exists():
            p.error(f"the final exam has already been run: see docs/{out.name}")
    elif exam:
        out, title, opened, first = None, "REHEARSAL", "**2018-2025 has not been opened.**", a.rehearse
        if first > settings.LAST_OPEN_YEAR:
            p.error(f"only years up to {settings.LAST_OPEN_YEAR} can be rehearsed")
    else:
        out, title, opened = DOCS / "CRSP_RESULTS.md", "Results on real CRSP data", "**2018-2025 has not been opened.**"
    first_test = f"{first}-01" if exam else None

    market = load_market(final_exam=a.final_exam)
    past = Past(market)
    say(f"loaded {market.close.shape[1]:,} stocks, {market.calendar[0].date()} to {market.calendar[-1].date()}")
    runs = {}
    for name, versions in (("Momentum", momentum_versions()), ("Mean reversion", reversal_versions())):
        runs[name] = wf.walk_forward(market, versions, past=past, first_test=first_test)
        say(f"{name}: done")

    choices = runs["Mean reversion"].choices
    span = choices.test_from.iloc[0], choices.test_to.iloc[-1]
    spy = wf.buy_and_hold_spy(market, *span)
    cash = market.cash_rate
    bills = wf.in_months(cash, tuple(pd.Period(m, "M") for m in span))

    main_rows = [describe(k, r.test, cash) for k, r in runs.items()]
    main_rows.append(describe("S&P 500 (SPY), buy and hold", spy, cash))
    grown = (1 + bills).prod()
    main_rows.append({"": "Treasury bills", "$10m became": f"${settings.ACCOUNT_USD * grown / 1e6:,.1f}m",
                      "a year": f"{grown ** (TRADING_DAYS / len(bills)) - 1:+.1%}", "Sharpe": "", "worst fall": "",
                      "trading cost a year": ""})
    jumps = [describe(k, r.test_no_jumps, cash) for k, r in runs.items()]
    by_year = pd.DataFrame({k: r.test.returns for k, r in runs.items()} | {"S&P 500 (SPY)": spy.returns})
    by_year = (1 + by_year).groupby(by_year.index.year).prod() - 1
    years = [{"": y, **{c: f"{v:+.1%}" for c, v in row.items()}} for y, row in by_year.iterrows()]
    picks = [{"": k, "times each version was chosen":
              ", ".join(f"{v}: {n}" for v, n in r.choices.chosen.value_counts().items())} for k, r in runs.items()]
    other = [{"": k, "trade days": r.test.n_rebalances, "holdings delisted": r.test.delist_hits,
              "trades postponed": r.test.postponed,
              "closed after 10 days with no price": r.test.given_up, "borrowing fee, total": f"{r.test.borrow_paid:.1%}",
              "interest earned, total": f"{r.test.interest_earned:.1%}"} for k, r in runs.items()]

    extra = []
    if exam:                    # decided before opening: the same two luck checks as up to 2017
        pairs = [("Momentum against the S&P 500", "Momentum", spy.returns),
                 ("Mean reversion against the S&P 500", "Mean reversion", spy.returns),
                 ("Mean reversion against Treasury bills", "Mean reversion", bills)]
        rows = []
        for name, k, against in pairs:
            r = runs[k].test.returns
            c = luck(r, against)
            rows.append({"": name, "lead a year": f"{c['lead']:+.1%}", "chance does this well": f"{c['luck']:.0%}",
                         "likely range of the true lead": f"{c['low']:+.1%} to {c['high']:+.1%}",
                         "t-stat": f"{t_stat(r - against):.2f}"})
        extra = ["## Skill or luck", table(rows)]

    text = "\n\n".join([
        f"# {title}, {span[0]} to {span[1]}",
        "Written by `run_crsp_backtest.py`. Test months only, after costs. The rules are in "
        "[CRSP_BACKTEST_PLAN.md](CRSP_BACKTEST_PLAN.md).",
        opened
        + f" {len(choices)} test windows of {settings.TEST_MONTHS} months.",
        "## Results", table(main_rows),
        "## The same trades with every flagged jump counted as 0%", table(jumps),
        "## Year by year (first and last years may be partial)", table(years),
        "## What the walk-forward chose", table(picks), "## Other counts", table(other), *extra]) + "\n"
    if out:
        out.write_text(text, encoding="utf-8")
        say(f"wrote docs/{out.name}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
