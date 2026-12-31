"""The results page for a free year: both strategies, and both loss estimates.

Summary numbers only. What is measured, and how, was fixed first in
docs/LIVE_2026_PLAN.md and docs/RISK_PLAN.md.
"""
from __future__ import annotations

import pandas as pd

from .. import tail_risk as tr
from .. import walkforward as wf
from ..crsp import settings

LEVELS = settings.VAR_LEVELS
FIRST, FIRST_NO_COSTS, SECOND = ("First version", "First version, trading costs left out",
                                 "Second version, adjusted for recent weeks")


def table(rows: list[dict]) -> str:
    cols = list(rows[0])
    head = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] + ["---:"] * (len(cols) - 1)) + "|"]
    return "\n".join(head + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows])


def total(name: str, returns: pd.Series, cash: pd.Series, costs: float | None = None) -> dict:
    """The whole stretch, not a yearly rate: half a year must not look like a year."""
    grown = (1 + returns).cumprod()
    fall = (grown / grown.cummax().clip(lower=1.0) - 1).min()
    return {"": name, "$10m became": f"${settings.ACCOUNT_USD * grown.iloc[-1] / 1e6:,.2f}m",
            "total": f"{grown.iloc[-1] - 1:+.1%}", "Sharpe, yearly": f"{wf.sharpe(returns, cash):.2f}",
            "worst fall": f"{fall:.1%}", "trading costs": "" if costs is None else f"{costs:.1%}"}


def risk_days(market, past, walk: wf.WalkForward, versions: list) -> pd.DataFrame:
    """Every test day: the real return, and the loss estimated for it at the close before.

    The second version may not be used before VAR_RECENT_FIRST_DAY, so on earlier days its
    columns are left out."""
    by_label = {v.label: v for v in versions}
    chosen = {m: by_label[r.chosen] for r in walk.choices.itertuples()
              for m in pd.period_range(r.test_from, r.test_to, freq="M")}
    held = {}
    account = wf.trade(market, past, chosen.__getitem__, min(chosen), max(chosen), on_close=held.__setitem__)
    span = (min(chosen), max(chosen))
    result = wf.in_months(account.returns, span)
    if not result.equals(walk.test.returns):
        raise RuntimeError("the account that was watched is not the one in the results")
    no_costs = tr.before_costs(result, wf.in_months(account.daily_costs, span))
    days, rows = market.calendar, []
    ask = (market.ret, market.spy["ret"])
    for day in result.index:
        before = days[days.get_loc(day) - 1]
        row = {"date": day, "result": result[day], "no_costs": no_costs[day],
               **tr.estimate(*ask, held[before], before, settings.VAR_WINDOW_DAYS, LEVELS)}
        if day >= pd.Timestamp(settings.VAR_RECENT_FIRST_DAY):
            second = tr.adjusted(*ask, held[before], before, day, settings.VAR_WINDOW_DAYS, LEVELS,
                                 settings.VAR_RECENT_WEIGHT, settings.VAR_RECENT_FIRST_DAY)
            row |= {f"second_{k}": v for k, v in second.items() if k != "filled"}
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


def risk_rows(days: pd.DataFrame, name: str, level: float) -> list[dict]:
    """Each version against its own kind of result, as docs/RISK_PLAN.md says. The first
    one is also shown without costs, so the two can be compared on the same results."""
    kinds = [(FIRST, "result", ""), (FIRST_NO_COSTS, "no_costs", "")]
    if f"second_var_{level:.0%}" in days:
        kinds.append((SECOND, "no_costs", "second_"))
    verdict = lambda p: f"{'passed' if p >= settings.VAR_TEST_LINE else 'FAILED'} ({p:.1%})"
    rows = []
    for label, result, start in kinds:
        h = tr.held_up(days[result], days[f"{start}var_{level:.0%}"], days[f"{start}es_{level:.0%}"], level)
        none = not h["past"]
        rows.append({"": f"{name}: {label[0].lower() + label[1:]}", "days past the line": f"{h['past']} of {h['days']}",
                     "expected": f"{h['expected']:.1f}", "right number?": verdict(h["count_p"]),
                     "spread out?": verdict(h["cluster_p"]),
                     "expected shortfall said": "" if none else f"{h['es_those_days']:.2%}",
                     "real average": "" if none else f"{h['average_loss_past']:.2%}"})
    return rows


def page(title: str, runs: dict, spy, bills: pd.Series, cash: pd.Series, risk: dict, gone: pd.DataFrame,
         lists: pd.DataFrame, new: pd.DataFrame, waiting: int, changed: int, practice: bool) -> str:
    """`runs`: name -> WalkForward. `risk`: name -> risk_days(). `waiting`: days on the check
    list with no answer. `changed`: returns put right by hand."""
    count = lambda n, one, many: f"{n} {one if n == 1 else many}"
    status = (f"**Not checked yet.** {count(waiting, 'day on the check list has', 'days on the check list have')} no answer."
              if waiting else f"Checked. {count(changed, 'daily return was', 'daily returns were')} put right by hand.")
    joined = lists.loc[lists["permno"] >= settings.FIRST_TEMPORARY_NUMBER, "permno"].nunique()
    text = [f"# {title}", "",
            "Written by `run_live_backtest.py`. The rules were fixed first: `docs/LIVE_2026_PLAN.md`. "
            "Free data, summary numbers only.", "", status, ""]
    if practice:
        text += ["This is practice on a year that was opened before. It tests the data, not the strategies.", ""]
    else:
        text += ["These results are **early**. A few months are too short to show skill, good or bad.", ""]
    rows = [total(k, r.test.returns, cash, r.test.costs_paid) for k, r in runs.items()]
    rows += [total("S&P 500 (SPY), buy and hold", spy.returns, cash)]
    grown = (1 + bills).prod()
    rows += [dict.fromkeys(rows[0], "") | {"": "Treasury bills", "$10m became": f"${settings.ACCOUNT_USD * grown / 1e6:,.2f}m",
                                           "total": f"{grown - 1:+.1%}"}]
    text += ["## Results", "", table(rows), "", "The same trades with every flagged jump counted as 0%:", "",
             table([total(k, r.test_no_jumps.returns, cash, r.test_no_jumps.costs_paid) for k, r in runs.items()]),
             "", "What the walk-forward chose:", "",
             table([{"months": f"{a.test_from} to {a.test_to}", **{k: r.choices["chosen"].iloc[i] for k, r in runs.items()}}
                    for i, a in enumerate(next(iter(runs.values())).choices.itertuples())]), "",
             "## Did the loss estimates hold up?", ""]
    for level in LEVELS:
        text += [f"### {level:.0%}: about 1 day in {round(1 / (1 - level))} should go past the line", "",
                 table([row for k, d in risk.items() for row in risk_rows(d, k, level)]), ""]
    if practice:
        text += [f"The second version may only be used from {settings.VAR_RECENT_FIRST_DAY}, so it is not here.", ""]
    text += ["## Companies", "",
             f"{len(lists):,} places on {lists['month'].nunique()} monthly lists went to {lists['permno'].nunique()} "
             f"companies. "
             f"{count(joined, 'of them was new to the market and has', 'of them were new to the market and have')} a temporary number.", ""]
    if len(gone):
        how = lambda r: ("no record" if pd.isna(r.return_used) else
                         f"{r.return_used:+.1%}" + ("" if r.terms_found or r.kind != "bought" else " (terms not found)"))
        text += ["On a list, and left the market:", "",
                 table([{"company": r.symbol, "last day": str(r.last_day.date()), "how": r.kind, "return on leaving": how(r)}
                        for r in gone.sort_values("last_day").itertuples()]), ""]
    text += ["## What this cannot tell you", "",
             "- Whether the strategies have skill. There are too few months.",
             "- What CRSP's data would show. It will be run again on CRSP's when that is out, and both will be kept.",
             "- How new companies did in their first months. They join the list only after their first report.",
             f"- With so few days, only about {len(next(iter(risk.values()))) * (1 - max(LEVELS)):.0f} should go past the "
             f"{max(LEVELS):.0%} line even when an estimate is right, so those tests say little.", ""]
    return "\n".join(text)
