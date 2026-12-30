"""How much could each strategy lose on a bad day, and did the estimates hold up?

    python run_crsp_risk.py work      # loss estimates for every day, and the replays
    python run_crsp_risk.py report    # writes docs/CRSP_RISK.md

The rules are in docs/RISK_PLAN.md, the calculations in engine/tail_risk.py. This only
measures: no trade changes. `work` saves its daily numbers in the git-ignored data
folder; the report has summary numbers only.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

from engine import tail_risk as tr
from engine import walkforward as wf
from engine.cross_section import Past, momentum_versions, reversal_versions
from engine.crsp import settings
from engine.crsp.loader import DATA_DIR
from engine.crsp.market import load_market
from run_crsp_backtest import table

FOLDER = DATA_DIR / "risk"
OUT = Path(__file__).resolve().parent / "docs" / "CRSP_RISK.md"
PERIODS = {"2005 to 2017": (None, f"{settings.LAST_OPEN_YEAR}-12"),
           "2018 to 2025": (f"{settings.LAST_OPEN_YEAR + 1}-01", None)}
LEVELS = settings.VAR_LEVELS


def one_period(market, past, versions, first_test, last_month) -> tuple[pd.DataFrame, dict]:
    """Every day of one account: its real return, and the loss estimated for that day
    at the close before. Also the last holdings."""
    plan = wf.walk_forward(market, versions, last_month, past=past, first_test=first_test)
    by_label = {v.label: v for v in versions}
    chosen = {m: by_label[r.chosen] for r in plan.choices.itertuples()
              for m in pd.period_range(r.test_from, r.test_to, freq="M")}
    held = {}
    account = wf.trade(market, past, chosen.__getitem__, min(chosen), max(chosen),
                       on_close=held.__setitem__)
    result = wf.in_months(account.returns, (min(chosen), max(chosen)))
    if not result.equals(plan.test.returns):
        raise RuntimeError("the account that was watched is not the one in the results")
    days, rows = market.calendar, []
    for day in result.index:
        before = days[days.get_loc(day) - 1]
        rows.append({"date": day, "result": result[day], **tr.estimate(
            market.ret, market.spy["ret"], held[before], before, settings.VAR_WINDOW_DAYS, LEVELS)})
    return pd.DataFrame(rows), held[result.index[-1]]


def work(market, say, folder=FOLDER) -> None:
    past, days, replays = Past(market), [], {}
    for name, versions in (("Momentum", momentum_versions()), ("Mean reversion", reversal_versions())):
        for period, (first, last) in PERIODS.items():
            rows, latest = one_period(market, past, versions, first, last)
            days.append(rows.assign(strategy=name, period=period))
            say(f"{name}, {period}: {len(rows):,} days")
        end = market.calendar[-1]               # `latest` is from the last period
        now = tr.estimate(market.ret, market.spy["ret"], latest, end, settings.VAR_WINDOW_DAYS, LEVELS)
        replays[name] = {"date": str(end.date()), "names": len(latest), "now": now, "crash": {}}
        for crash, (start, stop) in settings.REPLAYS.items():
            r = tr.replay(market.ret, market.spy["ret"], latest, start, stop)
            r.pop("returns")
            replays[name]["crash"][crash] = r | {"worst_date": str(r["worst_date"].date())}
    folder.mkdir(parents=True, exist_ok=True)
    pd.concat(days, ignore_index=True).to_parquet(folder / "days.parquet", index=False)
    market.spy["ret"].rename("ret").to_frame().to_parquet(folder / "spy.parquet")
    (folder / "replays.json").write_text(json.dumps(replays, indent=1), encoding="utf-8")


def report(folder=FOLDER, out=OUT) -> str:
    days = pd.read_parquet(folder / "days.parquet")
    spy = pd.read_parquet(folder / "spy.parquet")["ret"]
    replays = json.loads((folder / "replays.json").read_text(encoding="utf-8"))
    pct = lambda x: f"{x:.1%}"
    usd = lambda x: f"${x * settings.ACCOUNT_USD:,.0f}"
    verdict = lambda p: f"{'passed' if p >= settings.VAR_TEST_LINE else 'FAILED'} ({p:.1%})"
    text = ["# How much could the account lose on a bad day?", "",
            "Written by `run_crsp_risk.py`. The rules were fixed first: `docs/RISK_PLAN.md`. Real CRSP data, "
            "summary numbers only. Every loss is for one trading day, and dollars are for a $10 million account.",
            "", "## The latest stocks", ""]
    rows = []
    for name, r in replays.items():
        for level in LEVELS:
            v, e = r["now"][f"var_{level:.0%}"], r["now"][f"es_{level:.0%}"]
            rows.append({"": f"{name}, {level:.0%}", "loss not passed on most days (VaR)": f"{pct(v)}, {usd(v)}",
                         "average loss on the days that are worse (ES)": f"{pct(e)}, {usd(e)}"})
    text += [f"Stocks held at the close of {next(iter(replays.values()))['date']}, put through the "
             f"{settings.VAR_WINDOW_DAYS} trading days before.", "", table(rows), "", "## Did the estimates hold up?"]
    for level in LEVELS:
        rows, sizes = [], []
        for name in replays:
            mine = days[days.strategy == name].sort_values("date")
            for period in [*PERIODS, "2005 to 2025"]:
                d = mine if period == "2005 to 2025" else mine[mine.period == period]
                d = d.set_index("date")
                h = tr.held_up(d["result"], d[f"var_{level:.0%}"], d[f"es_{level:.0%}"], level)
                rows.append({"": f"{name}, {period}", "days past the line": f"{h['past']} of {h['days']:,}",
                             "expected": f"{h['expected']:.0f}", "share": f"{h['share']:.2%}",
                             "right number?": verdict(h["count_p"]), "spread out?": verdict(h["cluster_p"])})
                sizes.append({"": f"{name}, {period}", "expected shortfall said": f"{h['es_those_days']:.2%}",
                              "real average": f"{h['average_loss_past']:.2%}"})
        text += ["", f"### {level:.0%}: about 1 day in {round(1 / (1 - level))} should go past the line", "",
                 table(rows), "", "Average loss on the days past the line:", "", table(sizes)]
    text += ["", "### Days past the line, year by year", ""]
    rows = []
    for year, d in days.groupby(days["date"].dt.year):
        row = {"": year, "trading days": d["date"].nunique()}
        for name in replays:
            for level in LEVELS:
                s = d[d.strategy == name]
                row[f"{name}, {level:.0%}"] = int((-s["result"] > s[f"var_{level:.0%}"]).sum())
        rows.append(row)
    text += [table(rows), "", "## 2008 and March 2020", ""]
    for crash, (start, stop) in settings.REPLAYS.items():
        rows = []
        line = lambda label, r, note: {"": label, "total": f"{r['total']:+.1%}", "in dollars": f"{r['total'] * settings.ACCOUNT_USD / 1e6:+,.1f}m",
                                       "worst fall": pct(r["worst_fall"]), "worst day": pct(r["worst_day"]),
                                       "on S&P 500 moves": note}
        for name, r in replays.items():
            d = days[(days.strategy == name) & days["date"].between(start, stop)].set_index("date")["result"]
            rows.append(line(f"{name}: what the account went through", tr.path(d), ""))
            c = r["crash"][crash]
            rows.append(line(f"{name}: the latest stocks", c, f"{pct(c['filled'])} ({c['never_traded']} of {c['names']} not trading yet)"))
        rows.append(line("S&P 500", tr.path(spy.loc[start:stop]), ""))
        text += [f"### {crash}", "", table(rows), ""]
    fill = days.groupby("strategy")["filled"].agg(["mean", "max"])
    text += ["## What this cannot tell you", "",
             "- The estimates only know the past 500 days. A kind of crash that is not in them comes as a surprise.",
             "- They are for one day. Losses over several bad days in a row can be much larger.",
             "- They count price moves only, not trading costs or stocks that become impossible to sell.",
             "- Stocks with no price on a past day got the S&P 500's move, which is usually calmer. On average this was "
             + " and ".join(f"{pct(r['mean'])} of the {n.lower()} estimate (at most {pct(r['max'])})" for n, r in fill.iterrows()) + ".",
             "- In the replays, stocks that were not trading yet also got the S&P 500's move, so the 2008 replay of the "
             "latest stocks is rough.", ""]
    out.write_text("\n".join(text), encoding="utf-8", newline="\n")
    return "\n".join(text)


def main(argv) -> int:
    t0 = time.time()
    say = lambda x: print(f"[{time.time() - t0:4.0f}s] {x}", flush=True)
    step = argv[0] if argv else ""
    if step == "work":
        market = load_market(final_exam=True)       # 2018-2025 was opened on 2026-12-29
        say("loaded")
        work(market, say)
    elif step == "report":
        print(report())
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
