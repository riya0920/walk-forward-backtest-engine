"""Checks on the CRSP results, on the test months up to 2017.

    python run_crsp_checks.py

1. Mean reversion worked out a second way. `rebuild()` uses the raw CRSP files,
   counts units of each stock in dollars, and makes its own list of trades, costs
   and choices of version. It shares no code with the engine, only the agreed
   settings and the monthly lists of 500 stocks.
2. Skill or luck. Each strategy's daily lead over its benchmark is replayed
   DRAWS times in a world where the average lead is zero.
3. The same question asked in the usual ways: the t-stat, White's Reality Check
   and the deflated Sharpe ratio. The last two count every version tried.
4. Known patterns: how much of each result comes from the market, small
   companies, cheap companies and momentum, and what is left over. Needs
   python -m engine.crsp.factors, once.

2018-2025 is not read. Writes docs/CRSP_CHECKS.md, summary numbers only.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from engine.crsp import codes, factors, settings
from engine.multiple_testing import deflated_sharpe_ratio
from engine.reality_check import hansens_spa, whites_reality_check

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "crsp"
YEARS = range(2000, settings.LAST_OPEN_YEAR + 1)
SPY = 84398
DRAWS, BLOCK_DAYS, SEED = 5000, 20, 1


# ---- 1. the second calculation ------------------------------------------------------

def rebuild() -> dict:
    lists = pd.concat(pd.read_parquet(p) for y in YEARS
                      for p in DATA.glob(f"clean/2000_2025/universe/universe_{y}.parquet"))
    lists = lists.groupby(pd.to_datetime(lists["month"]).dt.strftime("%Y-%m"))["permno"].apply(list)
    ids = sorted({p for names in lists for p in names})
    cols = ["permno", "dlycaldt", "dlyprc", "dlyprcflg", "dlyopen", "dlyret", "dlyvol", "dlydelflg"]
    raw = pd.concat(pd.read_parquet(DATA / "daily" / f"daily_{y}.parquet", columns=cols,
                                    filters=[("permno", "in", ids + [SPY])]) for y in YEARS)
    days = np.sort(raw.loc[raw.permno == SPY, "dlycaldt"].unique())
    raw = raw[raw.permno != SPY]
    shape = len(days), len(ids)
    at = np.searchsorted(days, raw.dlycaldt.to_numpy()), np.searchsorted(ids, raw.permno.to_numpy())

    def grid(column):
        out = np.full(shape, np.nan)
        out[at] = raw[column].astype(float).to_numpy()
        return out

    gone = np.zeros(shape, bool)
    gone[at] = raw.dlydelflg.eq("Y").to_numpy()
    no_price = np.zeros(shape, bool)
    no_price[at] = raw.dlyprcflg.isin(codes.MISSING_PRICE_FLAGS).to_numpy()
    price = np.abs(grid("dlyprc"))
    price[(price == 0) | no_price | gone] = np.nan
    first = np.where(np.isfinite(grid("dlyopen")) & (grid("dlyopen") > 0), grid("dlyopen"), np.nan)
    ret = grid("dlyret")
    unknown = int((gone & np.isnan(ret)).sum())
    unit = np.cumprod(1 + np.nan_to_num(ret), axis=0)       # what one unit is worth at each close
    can = np.isfinite(first) & np.isfinite(price)
    unit_open = np.where(can, unit * first / price, unit)
    dead = np.maximum.accumulate(gone, axis=0)
    volume = (pd.DataFrame(price * grid("dlyvol"))
              .rolling(settings.VOLUME_WINDOW_DAYS, min_periods=1).mean().ffill().to_numpy())

    stamp = pd.DatetimeIndex(days)
    month = stamp.strftime("%Y-%m").to_numpy()
    week = stamp.isocalendar().week.to_numpy()
    bill = pd.read_parquet(DATA / "tbill" / "tbill_monthly.parquet")
    bill = dict(zip(pd.to_datetime(bill["date"]).dt.strftime("%Y-%m"), bill["rf"].astype(float)))
    count = dict(zip(*np.unique(month, return_counts=True)))
    cash_day = np.array([(1 + bill[m]) ** (1 / count[m]) - 1 for m in month])
    column = {p: k for k, p in enumerate(ids)}

    def pick(i, back):
        """Dollar weights decided at close i: long the biggest falls, short the biggest rises."""
        k = np.array([column[p] for p in sorted(lists[month[i + 1]])])
        k = k[np.isfinite(price[i, k]) & np.isfinite(price[i - back, k]) & ~dead[i, k]]
        change = unit[i, k] / unit[i - back, k]
        n, w = settings.HOLD_NAMES, np.zeros(len(ids))
        w[k[np.argsort(change, kind="stable")[:n]]] = settings.REVERSAL_SIDE_WEIGHT / n
        w[k[np.argsort(-change, kind="stable")[:n]]] = -settings.REVERSAL_SIDE_WEIGHT / n
        return w

    def fee(dollars, i, charge):
        """Cost in dollars of trading `dollars` of each stock, on volume known at close i."""
        share = np.minimum(dollars / np.maximum(volume[i], 1.0), 1.0)
        return np.where(dollars > 0, dollars * (3 + 120 * np.sqrt(share)) / 1e4, 0.0) * charge

    def account(version, start, end, charge=1.0):
        """Daily returns of $10m. `version`: month -> days looked back."""
        i0 = int(np.flatnonzero(month >= start)[0]) - 1
        i1 = int(np.flatnonzero(month <= end)[-1])
        units, cash, total = np.zeros(len(ids)), float(settings.ACCOUNT_USD), float(settings.ACCOUNT_USD)
        order, blank, out = pick(i0, version[start]), np.zeros(len(ids), int), {}
        for i in range(i0 + 1, i1 + 1):
            was, before = total, units * unit[i - 1]
            cash += cash * cash_day[i] + before[before < 0].sum() * settings.BORROW_ANNUAL / 252
            ended = gone[i] & (units != 0)
            cash += (units * unit[i])[ended].sum() - np.nansum(fee(np.abs(before), i - 1, charge)[ended])
            units[ended] = 0
            if order is not None:
                order[gone[i]] = np.nan                             # nan: nothing waiting
                go = can[i] & np.isfinite(order)
                now = units * unit_open[i]
                worth = cash + now.sum()
                paid = fee(np.where(go, np.abs(np.nan_to_num(order) * worth - now), 0), i - 1, charge)
                paid = np.nansum(paid)
                new = np.where(go, np.nan_to_num(order) * (worth - paid), now)
                cash += now.sum() - new.sum() - paid
                units = np.where(go, new / unit_open[i], units)
                order[go] = np.nan
                order = order if np.isfinite(order[units != 0]).any() or np.nansum(np.abs(order)) else None
            blank = np.where(np.isfinite(price[i]), 0, blank + 1)
            stuck = (blank > settings.MAX_GAP_DAYS) & (units != 0)
            if stuck.any():
                value = units * unit[i]
                cash += value[stuck].sum() - fee(np.abs(value), i, charge)[stuck].sum()
                units[stuck] = 0
            total = cash + (units * unit[i]).sum()
            out[stamp[i]] = total / was - 1
            if i < i1 and week[i] != week[i + 1]:
                order = pick(i, version[month[i + 1]])
        return pd.Series(out)

    every = sorted(set(month))
    alone = {d: account(dict.fromkeys(every, d), settings.FIRST_TRADE_MONTH, every[-1])
             for d in settings.REVERSAL_DAYS}
    extra = pd.DataFrame(alone).sub(pd.Series(cash_day, stamp), axis=0).dropna()
    label = extra.index.strftime("%Y-%m")
    shift = lambda m, k: str(pd.Period(m, "M") + k)

    def score(days_back, a, b):
        x = extra.loc[(label >= a) & (label <= b), days_back]
        return x.mean() / x.std()

    chosen, begin = {}, settings.FIRST_TRADE_MONTH
    while True:
        v0 = shift(begin, settings.TRAIN_MONTHS)
        t0 = shift(v0, settings.VALIDATE_MONTHS + settings.SKIP_MONTHS)
        t1 = shift(t0, settings.TEST_MONTHS - 1)
        if t1 > every[-1]:
            break
        ranked = sorted(alone, key=lambda d: -score(d, begin, shift(v0, -1)))[:settings.FINALISTS]
        best = max(ranked, key=lambda d: score(d, v0, shift(v0, settings.VALIDATE_MONTHS - 1)))
        chosen |= {t0: best, t1: best}
        begin = shift(begin, settings.TEST_MONTHS)
    span = min(chosen), max(chosen)
    return {"returns": account(chosen, *span), "no_costs": account(chosen, *span, charge=0.0),
            "chosen": chosen, "unknown_delist_returns": unknown}


# ---- the engine's own results --------------------------------------------------------

def engine() -> dict:
    from engine import walkforward as wf
    from engine.cross_section import Past, momentum_versions, reversal_versions
    from engine.crsp.market import load_market
    market = load_market()
    past = Past(market)
    mom, wait, rev = (wf.walk_forward(market, v, past=past) for v in (
        momentum_versions(), momentum_versions(settings.WAIT_MONTHS), reversal_versions()))
    span = rev.choices.test_from.iloc[0], rev.choices.test_to.iloc[-1]
    chosen = {m: int(r.chosen.split()[0]) for r in rev.choices.itertuples() for m in (r.test_from, r.test_to)}
    days = rev.test.returns.index
    tried = {f"{name}, {k}": r.reindex(days) for name, run in
             (("momentum", mom), ("momentum waiting", wait), ("mean reversion", rev))
             for k, r in run.version_returns.items()}
    return {"momentum": mom.test.returns, "reversal": rev.test.returns, "chosen": chosen,
            "tried": pd.DataFrame(tried),
            "spy": wf.buy_and_hold_spy(market, *span).returns, "bills": market.cash_rate.reindex(days)}


# ---- 2. skill or luck ------------------------------------------------------------------

def resampled_sums(x: np.ndarray, draws=DRAWS, block=BLOCK_DAYS, seed=SEED) -> np.ndarray:
    """Sums of `x` replayed in random blocks (stationary bootstrap, average length `block`)."""
    rng, n, out = np.random.default_rng(seed), len(x), []
    for size in [250] * (draws // 250):
        fresh = rng.random((size, n)) < 1 / block
        fresh[:, 0] = True
        begun = np.maximum.accumulate(np.where(fresh, np.arange(n), 0), axis=1)
        where = np.take_along_axis(rng.integers(0, n, (size, n)), begun, axis=1)
        out.append(x[(where + np.arange(n) - begun) % n].sum(axis=1))
    return np.concatenate(out)


def luck(returns: pd.Series, benchmark: pd.Series, **kw) -> dict:
    lead = (np.log1p(returns) - np.log1p(benchmark)).to_numpy()
    years = len(lead) / 252
    world = resampled_sums(lead - lead.mean(), **kw)            # the average lead is zero here
    low, high = np.quantile(world, [0.025, 0.975])
    yearly = lambda s: float(np.expm1(s / years))
    return {"lead": yearly(lead.sum()), "luck": float((world >= lead.sum()).mean()),
            "low": yearly(lead.sum() + low), "high": yearly(lead.sum() + high),
            "needed": yearly(np.quantile(world, 0.95))}


# ---- 3. the usual tests ------------------------------------------------------------------

def t_stat(lead: pd.Series) -> float:
    """The average daily lead over its standard error."""
    return float(lead.mean() / (lead.std() / np.sqrt(len(lead))))


def reality_check(versions: pd.DataFrame, benchmark: pd.Series) -> dict:
    """Could chance make the best of all these versions look this good?"""
    lead = versions.sub(benchmark, axis=0)
    kw = dict(n_boot=DRAWS, block_len=BLOCK_DAYS, seed=SEED)
    white, spa = whites_reality_check(lead.to_numpy(), **kw), hansens_spa(lead.to_numpy(), **kw)
    return {"best": lead.columns[white["best_index"]], "lead": white["best_mean_outperformance"] * 252,
            "luck": white["p_value"], "spa": spa["p_value"], "count": lead.shape[1]}


def deflated(versions: pd.DataFrame, bills: pd.Series) -> dict:
    """The best Sharpe ratio among all versions, against the best that chance would give."""
    extra = versions.sub(bills, axis=0)
    best = (extra.mean() / extra.std()).idxmax()
    d = deflated_sharpe_ratio(extra[best].to_numpy(), extra.shape[1])
    return {"best": best, "sharpe": d["sr_annualised"], "chance": d["benchmark_sr_per_period"] * 252 ** 0.5,
            "score": d["dsr"], "count": extra.shape[1]}


# ---- 4. known patterns ---------------------------------------------------------------------

def explain(extra: pd.Series, patterns: pd.DataFrame, lags: int = BLOCK_DAYS) -> dict:
    """Least squares: extra return = what is left over + amount x each pattern.
    `careful_t` allows for days that depend on the `lags` days before (Newey and West)."""
    x = np.column_stack([np.ones(len(patterns)), patterns.to_numpy(float)])
    y = extra.to_numpy(float)
    inverse = np.linalg.inv(x.T @ x)
    amounts = inverse @ x.T @ y
    missed = y - x @ amounts
    plain = np.sqrt(np.diag(inverse) * (missed @ missed) / (len(y) - x.shape[1]))
    pull = x * missed[:, None]
    middle = pull.T @ pull
    for k in range(1, lags + 1):
        near = pull[k:].T @ pull[:-k]
        middle += (1 - k / (lags + 1)) * (near + near.T)
    careful = np.sqrt(np.diag(inverse @ middle @ inverse))
    return {"left": amounts[0] * 252, "t": amounts[0] / plain[0], "careful_t": amounts[0] / careful[0],
            "amounts": dict(zip(patterns.columns, amounts[1:])),
            "amount_t": dict(zip(patterns.columns, amounts[1:] / careful[1:])),
            "share": 1 - missed.var() / y.var(), "total": y.mean() * 252}


def main() -> int:
    t0 = time.time()
    with ProcessPoolExecutor(2) as pool:
        jobs = pool.submit(engine), pool.submit(rebuild)
        e, r = (j.result() for j in jobs)
        tried, reversals = e["tried"], e["tried"].filter(like="mean reversion")
        checks = [pool.submit(reality_check, tried, e["spy"]),
                  pool.submit(reality_check, reversals, e["bills"])]
        checks = [c.result() for c in checks]
    a, b = e["reversal"], r["returns"]
    assert a.index.equals(b.index)
    grew = lambda x: settings.ACCOUNT_USD * float((1 + x).prod())
    same = sum(e["chosen"][m] == r["chosen"][m] for m in e["chosen"])
    rows = [("Momentum against the S&P 500", e["momentum"], e["spy"]),
            ("Mean reversion against the S&P 500", a, e["spy"]),
            ("Mean reversion against Treasury bills", a, e["bills"]),
            ("Mean reversion with no trading costs, against Treasury bills", r["no_costs"], e["bills"])]
    table = ["| | lead a year | luck alone does this well | likely range of the true lead | lead needed to rule out luck |",
             "|---|---:|---:|---:|---:|"]
    for name, x, y in rows:
        k = luck(x, y)
        table.append(f"| {name} | {k['lead']:+.1%} | {k['luck']:.0%} | {k['low']:+.1%} to {k['high']:+.1%} | {k['needed']:+.1%} |")
    usual = ["| t-stat | against the S&P 500 | against Treasury bills |", "|---|---:|---:|"]
    for name, x in (("Momentum", e["momentum"]), ("Mean reversion", a)):
        usual.append(f"| {name} | {t_stat(x - e['spy']):.2f} | {t_stat(x - e['bills']):.2f} |")
    usual += ["", "Above 2 is the usual line.", "",
              "| Reality Check | best version | its lead a year | chance does this well | Hansen's version |",
              "|---|---|---:|---:|---:|"]
    for name, c in zip(("against the S&P 500", "against Treasury bills"), checks):
        usual.append(f"| {c['count']} versions {name} | {c['best']} | {c['lead']:+.1%} | {c['luck']:.0%} | {c['spa']:.0%} |")
    d = deflated(tried, e["bills"])
    usual += ["", f"Deflated Sharpe: the best of {d['count']} versions is {d['best']}, Sharpe {d['sharpe']:.2f}. "
              f"Chance alone would give a best of about {d['chance']:.2f}. Score {d['score']:.0%}; 95% is the usual line."]
    known = factors.load(a.index)
    parts = [(n, explain(x - e["bills"], known)) for n, x in (
        ("Momentum", e["momentum"]), ("Mean reversion", a), ("Mean reversion with no trading costs", r["no_costs"]))]
    pattern = ["| | " + " | ".join(known.columns) + " | share of ups and downs explained |", "|---|" + "---:|" * 5]
    pattern += [f"| {n} | " + " | ".join(f"{k['amounts'][c]:.2f} (t {k['amount_t'][c]:.1f})" for c in known.columns)
                + f" | {k['share']:.0%} |" for n, k in parts]
    pattern += ["", "| | above Treasury bills, a year | left over, a year | t-stat | careful t-stat |", "|---|---:|---:|---:|---:|"]
    pattern += [f"| {n} | {k['total']:+.1%} | {k['left']:+.1%} | {k['t']:.2f} | {k['careful_t']:.2f} |" for n, k in parts]
    pattern += ["", "An amount of 1.00 moves one for one with that pattern. Left over is what the four patterns do not "
                "explain; a t-stat above 2 would suggest something new. Simple averages, not compounded. The careful "
                f"t-stat allows for days that depend on the {BLOCK_DAYS} before (Newey-West)."]
    text = "\n".join([
        f"# Checks on the CRSP results, {a.index[0]:%Y-%m} to {a.index[-1]:%Y-%m}", "",
        "Written by `run_crsp_checks.py`. 2018-2025 has not been opened.", "",
        "## 1. Mean reversion, worked out a second way", "",
        "| | engine | second calculation |", "|---|---:|---:|",
        f"| $10m became | ${grew(a):,.2f} | ${grew(b):,.2f} |",
        f"| version chosen | {len(e['chosen'])} test months | the same in {same} |", "",
        f"Biggest difference on any of {len(a):,} days: {float((a - b).abs().max()):.1e} of the account. "
        f"Delistings with no return in the raw files: {r['unknown_delist_returns']}.", "",
        "## 2. Skill or luck", "", *table, "",
        f"{DRAWS:,} replays of the daily lead in random blocks, {BLOCK_DAYS} days long on average, in a world "
        "where the average lead is zero. Under 5% in the second column would be hard to put down to luck. "
        f"The range holds 95% of the replays. With no costs, $10m became ${grew(r['no_costs']):,.0f}.", "",
        "The last row is borderline: 5% with 60-day blocks, 8% with 120-day blocks, "
        "and 16% without 2008 and 2009 (checked 2026-12-29).", "",
        "## 3. The usual tests", "", *usual, "",
        "## 4. Known patterns", "", *pattern, ""])
    (ROOT / "docs" / "CRSP_CHECKS.md").write_text(text, encoding="utf-8")
    print(text, f"\n[{time.time() - t0:.0f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
