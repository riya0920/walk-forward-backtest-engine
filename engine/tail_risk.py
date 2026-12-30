"""How much could the account lose on a bad day, and did that estimate hold up?

  estimate()   VaR and expected shortfall by historical simulation: the holdings of
               today, put through each of the past days.
  adjusted()   The same, made larger or smaller by how rough recent days were.
  held_up()    Were there about as many days past the line as there should be, and
               did they come in clusters? (Kupiec 1995, Christoffersen 1998)
  replay()     Today's holdings bought at the start of a past period and kept.

Every loss is a positive number, as a share of the account. The rules are in
docs/RISK_PLAN.md and the numbers in engine/crsp/settings.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2
from scipy.special import xlogy


def fill_with_market(moves: pd.DataFrame, market: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each stock's daily moves, with the market's move on days it has none.
    Returns the filled table and where it was filled. The original is unchanged."""
    if market.reindex(moves.index).isna().any():
        raise ValueError("the market itself has no move on some of these days")
    gaps = moves.isna()
    whole = np.where(gaps, market.reindex(moves.index).to_numpy(float)[:, None], moves.to_numpy(float))
    return pd.DataFrame(whole, moves.index, moves.columns), gaps


def tail(results: np.ndarray, level: float) -> tuple[float, float]:
    """(VaR, expected shortfall) of past daily results. With 500 days at 99%, the
    5th worst loss, and the average of the 5 worst."""
    losses = np.sort(-np.asarray(results, float))[::-1]
    if not np.isfinite(losses).all():
        raise ValueError("a past day has no result")
    k = int(round(len(losses) * (1 - level)))
    if k < 1:
        raise ValueError(f"{len(losses)} days are too few for {level:.0%}")
    return float(losses[k - 1]), float(losses[:k].mean())


def past_results(moves: pd.DataFrame, market: pd.Series, weights: dict, today,
                 days: int) -> tuple[np.ndarray, float]:
    """What today's holdings would have made on each of the `days` days up to and
    including `today`, and how much of that is filled with the market's moves."""
    end = moves.index.get_loc(today) + 1
    if end < days:
        raise ValueError(f"only {end} past days, {days} needed")
    names = list(weights)
    past, gaps = fill_with_market(moves.iloc[end - days:end][names], market)
    w = np.array([weights[t] for t in names], float)
    results = past.to_numpy() @ w if names else np.zeros(days)
    size = np.abs(w).sum()
    return results, float((gaps.to_numpy() * np.abs(w)).sum() / (days * size)) if size else 0.0


def estimate(moves: pd.DataFrame, market: pd.Series, weights: dict, today, days: int,
             levels) -> dict:
    """At the close of `today`, for the next day. Nothing later is used."""
    results, filled = past_results(moves, market, weights, today, days)
    out = {"filled": filled}
    for level in levels:
        out[f"var_{level:.0%}"], out[f"es_{level:.0%}"] = tail(results, level)
    return out


def roughness(results: np.ndarray, weight: float) -> float:
    """The size of recent days over the usual size. 2.0: recent days were twice as
    rough. `results` run from oldest to newest; each counts `weight` times the next."""
    squares = np.asarray(results, float) ** 2
    usual = squares.mean()
    if usual == 0:
        return 1.0
    w = weight ** np.arange(len(squares) - 1, -1, -1)
    return float(np.sqrt((w @ squares) / w.sum() / usual))


def adjusted(moves: pd.DataFrame, market: pd.Series, weights: dict, today, for_day, days: int,
             levels, recent_weight: float, first_day) -> dict:
    """The second version in docs/RISK_PLAN.md, for `for_day`, the trading day after
    `today`. Stops on any day before `first_day`: those years gave us the idea."""
    if pd.Timestamp(for_day) < pd.Timestamp(first_day):
        raise ValueError(f"the adjusted estimate may only be used from {first_day}, not for {for_day}")
    if pd.Timestamp(for_day) <= pd.Timestamp(today):
        raise ValueError("an estimate is for a later day than the one it is made on")
    results, filled = past_results(moves, market, weights, today, days)
    rough = roughness(results, recent_weight)
    out = {"filled": filled, "roughness": rough}
    for level in levels:
        var, es = tail(results, level)
        out[f"var_{level:.0%}"], out[f"es_{level:.0%}"] = var * rough, es * rough
    return out


def before_costs(returns: pd.Series, costs: pd.Series) -> pd.Series:
    """Daily returns with that day's trading costs added back."""
    return (1.0 + returns) / (1.0 - costs) - 1.0


def held_up(result: pd.Series, var: pd.Series, es: pd.Series, level: float) -> dict:
    """`result`: the account's real return each day. `var`, `es`: what was
    estimated for that same day at the close before."""
    past = (-result > var).to_numpy()
    n, x, p = len(past), int(past.sum()), 1 - level
    fit = lambda q, no, yes: xlogy(no, 1 - q) + xlogy(yes, q)      # log likelihood
    count_lr = -2 * (fit(p, n - x, x) - fit(x / n, n - x, x))
    a, b = past[:-1], past[1:]
    n00, n01, n10, n11 = ((~a & ~b).sum(), (~a & b).sum(), (a & ~b).sum(), (a & b).sum())
    share = lambda yes, no: yes / (yes + no) if yes + no else 0.0
    apart = fit(share(n01 + n11, n00 + n10), n00 + n10, n01 + n11)
    linked = fit(share(n01, n00), n00, n01) + fit(share(n11, n10), n10, n11)
    return {"days": n, "past": x, "expected": n * p, "share": x / n,
            "count_p": float(chi2.sf(max(count_lr, 0.0), 1)),
            "cluster_p": float(chi2.sf(max(-2 * (apart - linked), 0.0), 1)),
            "again_next_day": share(n11, n10),
            "average_loss_past": float(-result[past].mean()) if x else float("nan"),
            "es_those_days": float(es[past].mean()) if x else float("nan")}


def replay(moves: pd.DataFrame, market: pd.Series, weights: dict, start, end) -> dict:
    """The holdings bought at the close before `start` and kept to `end`."""
    names = list(weights)
    span, gaps = fill_with_market(moves.loc[start:end, names], market)
    w = np.array([weights[t] for t in names], float)
    account = 1.0 + ((1.0 + span).cumprod() - 1.0).to_numpy() @ w
    account = pd.Series(account, index=span.index)
    daily = account / account.shift(1, fill_value=1.0) - 1.0
    return {"returns": daily, **path(daily),
            "filled": float((gaps.to_numpy() * np.abs(w)).sum() / (len(span) * np.abs(w).sum())),
            "never_traded": int(gaps.all().sum()), "names": len(names)}


def path(daily: pd.Series) -> dict:
    """What a stretch of daily returns did: total, worst fall from a high, worst day."""
    grown = (1.0 + daily).cumprod()
    return {"total": float(grown.iloc[-1] - 1.0),
            "worst_fall": float((grown / grown.cummax().clip(lower=1.0) - 1.0).min()),
            "worst_day": float(daily.min()), "worst_date": daily.idxmin()}
