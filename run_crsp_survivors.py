"""How much would survivorship bias have flattered the results? Real CRSP data.

    python run_crsp_survivors.py lists      # 1. who survived, and their monthly lists
    python run_crsp_survivors.py refilled   # 2. both strategies, survivors only
    python run_crsp_survivors.py removed    # 3. the same, without refilling the lists
    python run_crsp_survivors.py report     # 4. writes docs/CRSP_SURVIVORS.md

A survivor is a stock still trading on the last day of the data. Nobody could have
known that list in 2005, so these runs CHEAT on purpose. They only measure the
size of the bias and are never a result of the strategies.

  refilled   each month's 500 largest companies, chosen among survivors only.
             This is what a list of today's companies would give. The main run.
  removed    the real monthly list of 500, with the companies that did not
             survive taken out. The lists are shorter, so 50 is a bigger share.

Everything else (costs, walk-forward, periods) is the same as the real results.
"Everything on the list" holds every listed stock in equal amounts, monthly: the
bias in the list itself, before any strategy picks from it.

Each step saves its daily returns in the git-ignored data folder. Run one step at
a time: each needs about 2 GB of memory.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from engine import walkforward as wf
from engine.cross_section import Past, momentum_versions, reversal_versions
from engine.crsp import settings, tbill
from engine.crsp.loader import DATA_DIR, years_in_window
from engine.crsp.market import DATE, SPY, load_market
from engine.crsp.store import load_clean, store_path, stored_calendar
from engine.crsp.universe_picker import build_universe_from_store
from run_crsp_backtest import table
from run_crsp_checks import luck, t_stat

FOLDER = DATA_DIR / "survivors"
OUT = Path(__file__).resolve().parent / "docs" / "CRSP_SURVIVORS.md"
PERIODS = {"March 2005 to December 2017": ("2005-03", f"{settings.LAST_OPEN_YEAR}-12"),
           "January 2018 to December 2025": (f"{settings.LAST_OPEN_YEAR + 1}-01", "2025-12")}
LISTED = "Everything on the list"


@dataclass(frozen=True)
class HoldAll:
    """Every stock on the month's list that has a price, in equal amounts."""
    label: str = LISTED

    def trades_on(self, past, i) -> bool:
        return past.is_month_end(i)

    def target(self, past, i, held):
        names = past.rise(past.listed(past.trade_month(i)), i, i, i).index
        return {t: 1.0 / len(names) for t in names} if len(names) else None


def survivors(last_day: pd.DataFrame) -> list[int]:
    """Stocks with a real price on the last day of the data, not delisted by then."""
    alive = (~last_day["delisted"].astype(bool) & ~last_day["day_missing"].astype(bool)
             & (last_day["dlyprc"].astype(float).abs() > 0))
    return sorted(int(p) for p in last_day.loc[alive, "permno"].unique())


def only(lists: dict, keep) -> dict:
    keep = set(keep)
    return {m: [t for t in names if t in keep] for m, names in lists.items()}


def build_lists(say) -> None:
    every = years_in_window()
    store = store_path(every)
    end = stored_calendar(store, every[-1:])[-1]
    last = load_clean(store, every[-1:], columns=["permno", DATE, "dlyprc", "delisted", "day_missing"], dates=[end])
    alive = survivors(last)
    say(f"{len(alive):,} stocks still trading on {end.date()}")
    lists = build_universe_from_store(store, every, permnos=alive)
    FOLDER.mkdir(parents=True, exist_ok=True)
    lists.to_parquet(FOLDER / "lists.parquet", index=False)
    pd.Series(alive, name="permno").to_frame().to_parquet(FOLDER / "alive.parquet", index=False)
    say(f"{lists.month.nunique()} lists, {lists.groupby('month').size().min()} to "
        f"{lists.groupby('month').size().max()} names, {lists.permno.nunique():,} different stocks")


def run(kind: str, say) -> None:
    alive = pd.read_parquet(FOLDER / "alive.parquet")["permno"].tolist()
    lists = pd.read_parquet(FOLDER / "lists.parquet") if kind == "refilled" else None
    market = load_market(final_exam=True, universe=lists)       # 2018-2025 was opened on 2026-12-29
    say(f"loaded {market.close.shape[1]:,} stocks")
    markets = {kind: market}
    if kind == "removed":
        markets = {"all": market, kind: replace(market, lists=only(market.lists, alive))}
    out = []
    for name, m in markets.items():
        past = Past(m)
        for period, span in PERIODS.items():
            runs = {LISTED: wf.trade(m, past, lambda month: HoldAll(), *span)}
            if name != "all":                   # the real strategy results are already saved
                first = None if span[0] == "2005-03" else span[0]
                for label, versions in (("Momentum", momentum_versions()), ("Mean reversion", reversal_versions())):
                    runs[label] = wf.walk_forward(m, versions, span[1], past=past, first_test=first).test
            for label, r in runs.items():
                daily = wf.in_months(r.returns, tuple(pd.Period(x, "M") for x in span))
                out.append(pd.DataFrame({"kind": name, "period": period, "strategy": label,
                                         "return": daily, "died": r.delist_hits}).rename_axis("date").reset_index())
                say(f"{name}, {period}, {label}: $10m became ${10 * (1 + daily).prod():.1f}m, {r.delist_hits} died")
            pd.concat(out).to_parquet(FOLDER / f"{kind}.parquet", index=False)


def report(say) -> None:
    data = all_returns()
    cash = tbill.load(stored_calendar(store_path(years_in_window()), years_in_window()))
    kinds = {"all": "the real lists", "refilled": "survivors, lists refilled to 500",
             "removed": "survivors, lists not refilled"}
    text = ["# How much would survivorship bias have flattered the results?", "",
            "Written by `run_crsp_survivors.py`. Real CRSP data, summary numbers only. After trading costs.", "",
            "These runs cheat on purpose. They pick only from stocks still trading on "
            f"{settings.END_DATE}, which nobody could have known at the time. They measure the size of the "
            "bias and are not results of the strategies.", "",
            "2018 to 2025 had already been opened for the final exam, so this run did not use up any unseen data."]
    alive = set(pd.read_parquet(FOLDER / "alive.parquet")["permno"])
    folder = store_path(years_in_window()) / "universe"
    real = pd.concat([pd.read_parquet(p) for p in sorted(folder.glob("universe_*.parquet"))])
    left = real.assign(alive=real["permno"].isin(alive)).groupby("month")["alive"].sum()
    text += ["", f"Of the 500 companies on the real list, these were still trading at the end: "
             + ", ".join(f"{int(left[pd.Timestamp(m)])} of the {pd.Timestamp(m):%B %Y} list"
                         for m in ("2005-03-01", "2018-01-01")) + "."]
    for period in PERIODS:
        rows, gaps = [], []
        for name in (LISTED, "Momentum", "Mean reversion"):
            got = {k: g.set_index("date")["return"] for k, g in
                   data[(data.period == period) & (data.strategy == name)].groupby("kind")}
            for k, label in kinds.items():
                r = got[k]
                grown = (1 + r).prod()
                rows.append({"": f"{name}: {label}", "$10m became": f"${10 * grown:,.1f}m",
                             "a year": f"{grown ** (252 / len(r)) - 1:+.1%}",
                             "Sharpe": f"{wf.sharpe(r, cash):.2f}"})
                if k != "all":
                    x = luck(r, got["all"])
                    gaps.append({"": f"{name}: {label}", "added a year": f"{x['lead']:+.1%}",
                                 "95% range": f"{x['low']:+.1%} to {x['high']:+.1%}",
                                 "t-stat": f"{t_stat(r - got['all']):.2f}"})
        text += ["", f"## {period}", "", table(rows), "", "What survivors only added, against the real lists:", "",
                 table(gaps)]
    text += ["", "The 95% range comes from replaying the daily differences in random blocks, as in "
             "`docs/CRSP_CHECKS.md`. A range that includes 0% means the difference could be chance.", "",
             "Refilling brings in smaller companies than the real list had, so part of the refilled gap can come "
             "from company size and not only from survival.", ""]
    OUT.write_text("\n".join(text), encoding="utf-8", newline="\n")
    say(f"wrote {OUT.name}")
    print("\n".join(text))


def all_returns() -> pd.DataFrame:
    """Every saved run, with the real strategy results from run_crsp_charts.py."""
    saved = pd.read_parquet(DATA_DIR / "charts" / "daily_returns.parquet")
    names = dict(zip(("2005 to 2017", "2018 to 2025"), PERIODS))
    parts = [pd.read_parquet(FOLDER / f"{k}.parquet") for k in ("refilled", "removed")]
    for old, period in names.items():
        for s in ("Momentum", "Mean reversion"):
            r = saved.loc[saved.period == old, s]
            parts.append(pd.DataFrame({"kind": "all", "period": period, "strategy": s,
                                       "return": r.to_numpy(), "date": r.index}))
    return pd.concat(parts, ignore_index=True)


def main(argv) -> int:
    t0 = time.time()
    say = lambda text: print(f"[{time.time() - t0:4.0f}s] {text}", flush=True)
    step = argv[0] if argv else ""
    if step == "lists":
        build_lists(say)
    elif step in ("refilled", "removed"):
        run(step, say)
    elif step == "report":
        report(say)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
