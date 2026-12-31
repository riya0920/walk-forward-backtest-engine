"""One year with free data: prices, the monthly top-500 lists, and the days to check.

    python run_live.py --year 2025            # practice: CRSP has this year too
    python run_live.py --year 2025 --again    # download again
    python run_live.py --year 2026 --open     # January to June 2026

The practice run knows only what was known on the last day of 2024, just as the 2026
run knows only what CRSP had on 31 December 2025. It is then compared with CRSP's own
2025 data. 2026 needs --open, because its prices have not been seen before, and it stops
at settings.LIVE_OPEN_UNTIL.

  1. prices    Alpaca, for every stock CRSP knew and every company new since
  2. lists     price times the share count from the latest SEC report filed by that day
  3. leaving   which companies were bought or removed, and what a shareholder got
  4. checking  against Yahoo, for the stocks on a list

Then run_live_backtest.py runs both strategies on it.

Needs the CRSP data, a WRDS login, the Alpaca keys and SEC_CONTACT_EMAIL. Everything is
written under data/live/, which git ignores. The days to check are in
data/live/<year>/check_list.csv: type the right return in `right_pct` (in percent, or "ok"
if Alpaca was right) and why in `reason`, then run this again.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from engine.crsp import codes, settings, tbill
from engine.crsp.loader import DATA_DIR, connect, years_in_window
from engine.crsp.store import load_clean, store_path
from engine.crsp.universe_picker import NEEDED, build_universe
from engine.live import ids, lists, market, prices as lp, sec, sources

LIVE_DIR = DATA_DIR.parent / "live"
STORE = store_path(years_in_window())
SPY = "SPY"
YEARS = (2025, 2026)


def must_be_opened(parser, year: int, opened: bool) -> None:
    """A year CRSP does not have yet was never seen, so it is not run by accident."""
    if year > pd.Timestamp(settings.END_DATE).year and not opened:
        parser.error(f"{year} has not been opened: add --open to do it (docs/LIVE_2026_PLAN.md)")


def known_stocks(year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The ordinary shares CRSP had on the last trading day of `year`, and their closes
    in its last month."""
    day = pd.read_parquet(DATA_DIR / f"daily/daily_{year}.parquet",
                          columns=["permno", "permco", "dlycaldt", "dlyprc", "shrout", "dlydelflg"],
                          filters=[("dlycaldt", ">=", pd.Timestamp(year, 12, 1))])
    day = day[day["dlydelflg"].ne(codes.DELISTING_ROW_FLAG) & day["dlyprc"].notna()]
    day = day.drop_duplicates(["permno", "dlycaldt"]).astype({"permno": int, "permco": int})
    last = day[day["dlycaldt"].eq(day["dlycaldt"].max())]
    names = pd.read_parquet(DATA_DIR / f"names/names_{year}.parquet")
    names = names[(names["secinfostartdt"] <= last["dlycaldt"].max())
                  & (names["secinfoenddt"] >= last["dlycaldt"].max())]
    for column, allowed in codes.COMMON_SHARE_FIELDS.items():
        names = names[names[column].isin(allowed)]
    names = names.drop_duplicates("permno").astype({"permno": int})[["permno", "ticker", "securitynm"]]
    stocks = names.merge(last[["permno", "permco"]].assign(shares=last["shrout"].astype(float) * 1000), on="permno")
    close = pd.DataFrame({"permno": day["permno"], "date": day["dlycaldt"],
                          "close": day["dlyprc"].astype(float).abs()})
    return stocks, close[close["permno"].isin(stocks["permno"])]


def save(path: Path, out) -> None:
    """Written whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(out, f)
    os.replace(tmp, path)


def kept(path: Path, again: bool, asked, make):
    """The saved download if it was for the same question (`asked`), or a new one."""
    asked = hashlib.sha256(repr(asked).encode()).hexdigest()
    if path.exists() and not again:
        saved = pd.read_pickle(path)
        if isinstance(saved, dict) and saved.get("asked") == asked:
            return saved["out"]
    out = make()
    save(path, {"asked": asked, "out": out})
    return out


def january_list(year: int) -> pd.DataFrame:
    """The first list of the year, from CRSP's last day of the year before."""
    days = pd.read_parquet(DATA_DIR / f"daily/daily_{year - 1}.parquet", columns=["dlycaldt"],
                           filters=[("dlycaldt", ">=", pd.Timestamp(year - 1, 12, 20))])["dlycaldt"]
    data = load_clean(STORE, [year - 1], columns=NEEDED, dates=[days.max()])
    return build_universe(data, [f"{year}-01"])


# ---- how close to CRSP? -----------------------------------------------------------

def prices_against_crsp(table: pd.DataFrame, year: int, permnos) -> list[str]:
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


def lists_against_crsp(ours: pd.DataFrame, crsp: pd.DataFrame, real: pd.Series,
                       names: pd.Series) -> list[str]:
    """`real`: CRSP's number for each temporary one."""
    ours = ours.assign(permno=ours["permno"].map(real).fillna(ours["permno"]).astype(int))
    out = []
    for month, mine in ours.groupby("month"):
        theirs = crsp[crsp["month"] == month].set_index("permno")
        mine = mine.set_index("permno")
        extra, missed = mine.index.difference(theirs.index), theirs.index.difference(mine.index)
        far = [p for p in missed if theirs["rank"][p] <= 450]
        out.append(f"{month:%b}: {len(mine.index.intersection(theirs.index))} of {len(theirs)} the same"
                   + (f"; missing although CRSP ranks them in the top 450: "
                      f"{', '.join(f'{names.get(p, p)} ({theirs['rank'][p]})' for p in far)}" if far else ""))
    return out


# ---- the run ------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--year", type=int, required=True, choices=YEARS)
    p.add_argument("--open", action="store_true", help="needed for 2026: shows prices nobody has seen")
    p.add_argument("--again", action="store_true", help="download again")
    a = p.parse_args(argv)
    must_be_opened(p, a.year, a.open)
    t0, folder = time.time(), LIVE_DIR / str(a.year)
    say = lambda text: print(f"[{time.time() - t0:4.0f}s] {text}", flush=True)
    get = lambda name, asked, make: kept(folder / f"{name}.pkl", a.again, asked, make)

    # 1. prices
    stocks, close = known_stocks(a.year - 1)
    first, asof, end = close["date"].min().date(), close["date"].max().date(), min(f"{a.year}-12-31", settings.LIVE_OPEN_UNTIL)
    match = get("symbols", (sorted(stocks["permno"]), asof), lambda: lp.match_symbols(
        stocks, close, lambda s: sources.bars(s, first, asof, asof)[["symbol", "date", "close"]]))
    stocks = stocks.merge(match, on="permno", how="left")
    lost = stocks[stocks["symbol"].isna()]
    say(f"{len(stocks):,} ordinary shares known on {asof}: {len(match):,} matched to an Alpaca symbol by price")

    def tables():
        db = connect()
        try:
            tbill.download(db, folder, end)
            return ids.download(db, str(asof))
        finally:
            db.close()
    crsp_ids, company = get("ids", (asof, end), tables)
    early = pd.Timestamp(asof) - pd.Timedelta(settings.REPORT_LOOKBACK_DAYS + 60, "D")
    events = get("events", (early, end, sources.KINDS), lambda: sources.events(early.date(), end))
    old = [*match["symbol"], SPY]
    history = lp.follow(old, events.get("name_changes"), asof)
    newest = history.drop_duplicates("asked", keep="last").set_index("asked")["symbol"]
    links = ids.link(crsp_ids, company, match.assign(symbol=match["symbol"].map(newest)))
    maybe = ids.maybe_new(company, crsp_ids[crsp_ids["permno"].isin(stocks["permno"])], history["symbol"], asof)
    say(f"{links['permno'].nunique():,} linked to an SEC number; {len(maybe):,} other US shares may be new")

    today = pd.Timestamp.now().date()          # the table has today's symbols
    with ThreadPoolExecutor(2) as pool:
        both = lambda adjusted: pd.concat([
            sources.bars(old, asof, end, asof, adjusted),
            sources.bars(maybe["tic"], first, end, today, adjusted)], ignore_index=True)
        asked = (sorted(old), sorted(maybe["tic"]), asof, end)
        jobs = [pool.submit(get, name, asked, lambda adj=adj: both(adj)) for name, adj in (("raw", False), ("adjusted", True))]
        raw, adjusted = [j.result() for j in jobs]
    begun = raw[raw["symbol"].isin(maybe["tic"])].groupby("symbol")["date"].min()
    begun = begun[begun > pd.Timestamp(asof)].rename("first_day").reset_index()
    found = begun.merge(maybe.rename(columns={"tic": "symbol", "conm": "name"}), on="symbol")
    path = folder / "new_companies.pkl"
    new = lists.number_new_companies(found, pd.read_pickle(path) if path.exists() else None)
    save(path, new)
    say(f"{len(new)} new companies given a temporary number")

    heirs = new[new["cik"].isin(links["cik"])]
    if len(heirs):
        say(f"new shares of a company already known: {', '.join(heirs['symbol'] + ' (' + heirs['name'] + ')')}")

    every = pd.concat([stocks.dropna(subset=["symbol"]), new], ignore_index=True)
    # a new company is asked for by its newest symbol, so it has only one
    history = pd.concat([history, new[["symbol"]].assign(
        asked=new["symbol"], first=pd.Timestamp(first), last=pd.Timestamp.max.normalize())], ignore_index=True)
    use = [*every["symbol"], SPY]
    raw, adjusted = raw[raw["symbol"].isin(use)], adjusted[adjusted["symbol"].isin(use)]
    table = lp.daily_returns(raw, adjusted, events, history)
    table = table[table["date"] > pd.Timestamp(asof)].merge(every[["permno", "symbol"]], on="symbol", how="left")
    days = table.loc[table["symbol"].eq(SPY), "date"]
    say(f"{len(table):,} stock-days over {len(days)} trading days, "
        f"{int(table['rebuilt'].sum())} doubled dividends put right")

    # 2. lists
    wide = table.dropna(subset=["permno"]).astype({"permno": int}).pivot(index="date", columns="permno", values="close")
    month_ends = days.groupby(days.dt.to_period("M")).max().iloc[:-1]       # the last one is for a month not run
    splits = lp.splits_of(events, history.assign(first=history["first"].where(
        history["asked"].duplicated(), early))).merge(every[["permno", "symbol"]], left_on="asked", right_on="symbol")
    base = stocks.set_index("permno")["shares"]
    counted = pd.DataFrame({"permno": base.index, "filed": pd.Timestamp(asof), "counted": pd.Timestamp(asof),
                            "shares": base.to_numpy()})
    dollars = table.dropna(subset=["permno"]).astype({"permno": int})
    dollars = (dollars["close"] * dollars["volume"]).groupby(
        [dollars["date"].dt.to_period("M"), dollars["permno"]]).mean()
    reach = set(new["permno"])
    for day in month_ends:
        size = (wide.loc[day] * lists.shares_on(day, counted, splits)).dropna()
        reach |= set(size.nlargest(settings.CANDIDATES).index)
        reach |= set(dollars[day.to_period("M")].nlargest(settings.CANDIDATES).index)
    reach |= set(every.loc[every["permco"].isin(every.loc[every["permno"].isin(reach), "permco"]), "permno"])
    wanted = every[every["permno"].isin(reach)]
    links = pd.concat([links, new[["permno", "cik"]]], ignore_index=True).astype(int)
    ciks = links.loc[links["permno"].isin(reach), "cik"].unique()
    since = (month_ends.iloc[0] - pd.Timedelta(settings.REPORT_LOOKBACK_DAYS, "D")).date()
    quick = get("counts", (sorted(ciks), since, month_ends.iloc[-1]), lambda: sec.counts(ciks, since, month_ends.iloc[-1].date()))
    gaps = [c for c in ciks if lists.has_gap(quick.loc[quick["cik"] == c, "filed"], month_ends)]
    say(f"{len(reach)} stocks could be big enough: {len(ciks)} SEC numbers, {len(gaps)} need the full reports")
    full = get("reports", (sorted(gaps), since, month_ends.iloc[-1]), lambda: sec.reports(gaps, since, month_ends.iloc[-1].date()))
    counts = lists.stock_counts(wanted, links, quick, full, asof).reset_index(drop=True)
    counts, typos = lists.drop_typos(counts, base, splits, asof)
    typos = typos.merge(every[["permno", "symbol"]], on="permno")
    typos.to_csv(folder / "counts_not_used.csv", index=False)
    say(f"{len(typos)} share counts not used because they cannot be right (counts_not_used.csv): "
        f"{', '.join(sorted(typos['symbol'].unique()))}")
    company_of = every.set_index("permno")["permco"].astype(int)
    made = [january_list(a.year)]
    for day in month_ends:
        made.append(lists.make_list(day, wide.loc[day], lists.shares_on(day, counts, splits), company_of))
    ours = pd.concat(made, ignore_index=True)
    save(folder / "lists.pkl", ours)
    none = wanted[~wanted["permno"].isin(counts["permno"]) & ~wanted["permno"].isin(new["permno"])]
    none[["permno", "symbol"]].to_csv(folder / "no_share_count.csv", index=False)
    say(f"{len(made)} lists made; no share count for {len(none)} older stocks: {', '.join(none['symbol'])}")

    # 3. leaving
    mine = table[table["permno"].isin(ours["permno"])]
    closes = table.set_index(["symbol", "date"])["close"]

    def buyer_close(symbol, date):
        if not isinstance(symbol, str) or not re.fullmatch(ids.SYMBOL, symbol):
            return None                 # not a share: a right to a later payment, for example
        asked = history[(history["symbol"] == symbol) & (history["first"] <= date) & (history["last"] >= date)]["asked"]
        for s in asked:
            if (s, date) in closes.index:
                return float(closes[s, date])
        other = sources.bars([symbol], date.date(), date.date(), date.date())      # a buyer not in our stocks
        return float(other["close"].iloc[0]) if len(other) else None

    gone = market.leavers(mine, days, events, history, buyer_close)
    save(folder / "leavers.pkl", gone)
    gone.to_csv(folder / "leavers.csv", index=False)
    say(f"{len(gone)} stocks that were on a list left the market: "
        + ", ".join(f"{r.symbol} {r.kind}" + (f" {r.return_used:+.2%}" if pd.notna(r.return_used) else "")
                    for r in gone.itertuples()))

    # 4. checking
    span = mine.groupby("symbol")["date"].agg(["min", "max", "size"])
    due = sum(int(((days >= lo) & (days <= hi)).sum()) for lo, hi in zip(span["min"], span["max"]))
    say(f"{mine['permno'].nunique()} stocks were on a list: {due - int(span['size'].sum())} days with no price "
        f"between a stock's first and last day")
    newest = history.drop_duplicates("asked", keep="last").set_index("asked")["symbol"]
    now = {newest[s]: s for s in mine["symbol"].unique()}                  # Yahoo knows only the newest symbol
    yahoo = get("yahoo", (sorted(now), asof, end), lambda: sources.yahoo_returns(now, asof, end))
    yahoo = yahoo.assign(symbol=yahoo["symbol"].map(now)).dropna(subset=["symbol"])
    off, unchecked = lp.compare(mine, yahoo, lp.unclear_dividends(events, history))
    path = folder / "check_list.csv"
    checks = lp.check_list(off, lp.read_answers(path))
    lp.save_check_list(checks, path)
    table, waiting = lp.use_answers(table, checks)
    save(folder / "prices.pkl", table)
    say(f"{len(off)} days to check (Yahoo differs by more than {settings.SOURCE_GAP:.0%}, or an unclear dividend); "
        f"{len(unchecked)} stocks could not be checked: {', '.join(unchecked)}")
    print("not checked yet" if waiting else "checked", f"({waiting} days waiting)")
    print(checks.drop(columns="permno").to_string(index=False))

    if not (STORE / f"universe/universe_{a.year}.parquet").exists():
        return 0
    print(f"\nAgainst CRSP's own {a.year} data")
    crsp = pd.read_parquet(STORE / f"universe/universe_{a.year}.parquet")
    names = pd.read_parquet(DATA_DIR / f"names/names_{a.year}.parquet").sort_values("secinfoenddt")
    names = names.dropna(subset=["ticker"]).drop_duplicates("permno", keep="last").set_index("permno")["ticker"]
    print(f"on a CRSP list but not matched to a symbol: {stocks.loc[lost.index, 'permno'].isin(crsp['permno']).sum()}")
    for text in prices_against_crsp(table, a.year, set(crsp["permno"]) & set(match["permno"])):
        print(text)
    theirs = pd.read_parquet(DATA_DIR / f"delist/delist_{a.year}.parquet").set_index("permno")["delret"]
    print("returns on leaving, ours and CRSP's: " + ", ".join(
        f"{r.symbol} {r.return_used or 0:+.2%} {float(theirs.get(r.permno, float('nan'))):+.2%}" for r in gone.itertuples()))
    for text in lists_against_crsp(ours, crsp, ids.crsp_numbers(new, company, crsp_ids), names):
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
