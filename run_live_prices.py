"""Get a year of free prices, check them, and list the days a person must look at.

    python run_live_prices.py --year 2025            # practice: CRSP has this year too
    python run_live_prices.py --year 2025 --again    # download again

The practice run knows only what was known on the last day of 2024, just as the 2026
run knows only what CRSP had on 31 December 2025. It is then compared with CRSP's own
2025 data. 2026 cannot be run yet.

Needs the CRSP data and the Alpaca keys. Everything is written under data/live/, which
git ignores. The days to check are in data/live/<year>/check_list.csv: type the right
return in `right_pct` (in percent, or "ok" if Alpaca was right) and why in `reason`,
then run this again.
"""
from __future__ import annotations

import argparse
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from engine.crsp import codes, settings
from engine.crsp.loader import DATA_DIR
from engine.live import prices as lp
from engine.live import sources

LIVE_DIR = DATA_DIR.parent / "live"
SPY = "SPY"


def known_stocks(year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The ordinary shares CRSP had on the last trading day of `year`, and their closes
    in its last month."""
    day = pd.read_parquet(DATA_DIR / f"daily/daily_{year}.parquet",
                          columns=["permno", "dlycaldt", "dlyprc", "dlydelflg"],
                          filters=[("dlycaldt", ">=", pd.Timestamp(year, 12, 1))])
    day = day[day["dlydelflg"].ne(codes.DELISTING_ROW_FLAG) & day["dlyprc"].notna()]
    close = pd.DataFrame({"permno": day["permno"].astype(int), "date": day["dlycaldt"],
                          "close": day["dlyprc"].astype(float).abs()}).drop_duplicates(["permno", "date"])
    last = close["date"].max()
    names = pd.read_parquet(DATA_DIR / f"names/names_{year}.parquet")
    names = names[(names["secinfostartdt"] <= last) & (names["secinfoenddt"] >= last)]
    for column, allowed in codes.COMMON_SHARE_FIELDS.items():
        names = names[names[column].isin(allowed)]
    alive = close.loc[close["date"].eq(last), "permno"]
    names = names[names["permno"].isin(alive)].drop_duplicates("permno")
    return names[["permno", "ticker", "securitynm"]], close[close["permno"].isin(names["permno"])]


def kept(path: Path, again: bool, make):
    """The saved download, or a new one. Written whole or not at all."""
    if path.exists() and not again:
        return pd.read_pickle(path)
    out = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(out, f)
    os.replace(tmp, path)
    return out


def against_crsp(table: pd.DataFrame, year: int, permnos) -> list[str]:
    """How close the free prices were to CRSP's, for the stocks given."""
    d = pd.read_parquet(DATA_DIR / f"daily/daily_{year}.parquet",
                        columns=["permno", "dlycaldt", "dlyprc", "dlyopen", "dlyret", "dlydelflg"],
                        filters=[("permno", "in", [int(p) for p in permnos])])
    d = d[d["dlydelflg"].ne(codes.DELISTING_ROW_FLAG) & d["dlyprc"].notna()]
    d = d.drop_duplicates(["permno", "dlycaldt"]).rename(columns={"dlycaldt": "date"})
    m = d.merge(table, on=["permno", "date"], how="left")
    have = m[m["close"].notna()]
    near = lambda a, b: 100 * ((a.astype(float) / b.astype(float).abs() - 1).abs() <= 0.001).mean()
    off = (have["ret"] - have["dlyret"].astype(float)).abs().dropna()
    bad = have.loc[off[off > settings.SOURCE_GAP].index]
    return [f"stock-days in CRSP {len(m):,}, with a free price {len(have):,} ({100 * len(have) / len(m):.2f}%)",
            f"closes within 0.1%: {near(have['close'], have['dlyprc']):.2f}%, "
            f"opens within 0.1%: {near(have['open'], have['dlyopen']):.2f}%",
            f"returns within 0.1 points: {100 * (off <= 0.001).mean():.3f}%, "
            f"off by more than 1 point: {len(bad)} days",
            *(f"    {r.symbol} {r.date.date()}  CRSP {100 * float(r.dlyret):.2f}%  ours {100 * r.ret:.2f}%"
              for r in bad.itertuples())]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--year", type=int, required=True, choices=[2025])
    p.add_argument("--again", action="store_true", help="download again")
    a = p.parse_args(argv)
    t0, folder = time.time(), LIVE_DIR / str(a.year)
    say = lambda text: print(f"[{time.time() - t0:4.0f}s] {text}", flush=True)

    stocks, close = known_stocks(a.year - 1)
    first, asof, end = close["date"].min().date(), close["date"].max().date(), f"{a.year}-12-31"
    say(f"{len(stocks):,} ordinary shares known on {asof}")
    match = kept(folder / "symbols.pkl", a.again, lambda: lp.match_symbols(
        stocks, close, lambda s: sources.bars(s, first, asof, asof)[["symbol", "date", "close"]]))
    lost = stocks[~stocks["permno"].isin(match["permno"])]
    say(f"{len(match):,} matched to an Alpaca symbol by price, {len(lost)} not")

    symbols = [*match["symbol"], SPY]
    with ThreadPoolExecutor(3) as pool:
        raw, adjusted, events = [job.result() for job in (
            pool.submit(kept, folder / "raw.pkl", a.again, lambda: sources.bars(symbols, asof, end, asof)),
            pool.submit(kept, folder / "adjusted.pkl", a.again,
                        lambda: sources.bars(symbols, asof, end, asof, adjusted=True)),
            pool.submit(kept, folder / "events.pkl", a.again, lambda: sources.events(asof, end)))]
    history = lp.follow(symbols, events.get("name_changes"), asof)
    table = lp.daily_returns(raw, adjusted, events, history)
    table = table[table["date"] > pd.Timestamp(asof)].merge(match, on="symbol", how="left")
    days = table.loc[table["symbol"].eq(SPY), "date"]
    say(f"{len(table):,} stock-days over {len(days)} trading days, "
        f"{int(table['rebuilt'].sum())} doubled dividends put right")

    lists = pd.read_parquet(DATA_DIR / f"universe/universe_{a.year}.parquet")
    listed = set(lists["permno"].astype(int))
    mine = table[table["permno"].isin(listed)]
    say(f"{len(listed)} stocks were on a {a.year} top-500 list: {mine['permno'].nunique()} have prices, "
        f"{len(listed & set(lost['permno']))} were not matched, "
        f"{len(listed - set(stocks['permno']))} were not in CRSP on {asof}")
    span = mine.groupby("symbol")["date"].agg(["min", "max", "size"])
    due = pd.Series([int(((days >= lo) & (days <= hi)).sum()) for lo, hi in zip(span["min"], span["max"])], span.index)
    say(f"{int((due - span['size']).sum())} days with no price between a stock's first and last day; "
        f"{int((span['max'] < days.max()).sum())} stocks stopped trading before the end")

    # Yahoo knows only the newest symbol
    newest = history.drop_duplicates("asked", keep="last").set_index("asked")["symbol"]
    now = mine["symbol"].drop_duplicates().map(newest).tolist()
    yahoo = kept(folder / "yahoo.pkl", a.again, lambda: sources.yahoo_returns(now, asof, end))
    back = {v: k for k, v in newest.items()}
    yahoo = yahoo.assign(symbol=yahoo["symbol"].map(back))
    off, unchecked = lp.compare(mine, yahoo, lp.unclear_dividends(events, history))
    path = folder / "check_list.csv"
    checks = lp.check_list(off, lp.read_answers(path))
    lp.save_check_list(checks, path)
    table, waiting = lp.use_answers(table, checks)
    kept(folder / "prices.pkl", True, lambda: table)
    say(f"{len(off)} days to check (Yahoo differs by more than {settings.SOURCE_GAP:.0%}, or an unclear dividend); "
        f"{len(unchecked)} stocks could not be checked: {', '.join(unchecked)}")
    print("not checked yet" if waiting else "checked", f"({waiting} days waiting)")

    print(f"\nAgainst CRSP's own {a.year} data")
    for text in against_crsp(table, a.year, listed & set(match["permno"])):
        print(text)
    print("\nnot matched, and on a list:", stocks[stocks["permno"].isin(listed & set(lost["permno"]))]["ticker"].tolist())
    print(checks.drop(columns="permno").to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
