"""Draw the README's charts from the CRSP results.

    pip install matplotlib
    python run_crsp_charts.py            # redraw from the saved daily returns
    python run_crsp_charts.py --fresh    # work the daily returns out again first

The daily returns are saved under data/crsp/, which git ignores. Only the
pictures go in the repo, in docs/charts/. 2018-2025 is used as it was in the
final exam: nothing is chosen or changed here.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from engine.crsp import settings

ROOT = Path(__file__).resolve().parent
SAVED = ROOT / "data" / "crsp" / "charts" / "daily_returns.parquet"
OUT = ROOT / "docs" / "charts"
PERIODS = {"2005 to 2017": (None, "2017-12"), "2018 to 2025": ("2018-01", "2025-12")}
NAMES = ["Momentum", "S&P 500", "Mean reversion", "Treasury bills"]
COLOR = {"Momentum": "#257de0", "Mean reversion": "#f47230", "S&P 500": "#00b894", "Treasury bills": "#9a9a9a"}
INK, QUIET, GRID, PAGE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def work_out() -> pd.DataFrame:
    """Daily returns of every line, for both periods."""
    from engine import walkforward as wf
    from engine.cross_section import Past, momentum_versions, reversal_versions
    from engine.crsp.market import load_market
    market = load_market(final_exam=True)
    past, parts = Past(market), []
    for period, (first, last) in PERIODS.items():
        runs = [wf.walk_forward(market, v, last_month=last, past=past, first_test=first)
                for v in (momentum_versions(), reversal_versions())]
        days = runs[0].test.returns.index
        spy = wf.buy_and_hold_spy(market, runs[0].choices.test_from.iloc[0], last).returns
        parts.append(pd.DataFrame({"period": period, "Momentum": runs[0].test.returns, "S&P 500": spy,
                                   "Mean reversion": runs[1].test.returns,
                                   "Treasury bills": market.cash_rate.reindex(days)}))
    return pd.concat(parts)


def style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(length=0, colors=QUIET, labelsize=12)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=180, facecolor=PAGE)


def growth(plt, daily: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, period in zip(axes, PERIODS):
        d = daily.loc[daily.period == period, NAMES]
        money = (1 + d).cumprod() * settings.ACCOUNT_USD / 1e6
        week = money.groupby(money.index.to_period("W")).tail(1)
        start = pd.DataFrame(10.0, index=[money.index[0] - pd.Timedelta(days=1)], columns=NAMES)
        week = pd.concat([start, week])
        for name in reversed(NAMES):
            ax.plot(week.index, week[name], color=COLOR[name], lw=2, solid_capstyle="round", label=name)
        ends = money.iloc[-1].sort_values(ascending=False)
        height = None
        for name, value in ends.items():
            height = value if height is None else min(value, height - 1.9)      # keep labels apart
            for text, shift, color, size in (("\u25cf", 7, COLOR[name], 13), (f"${value:.1f}m", 22, INK, 12)):
                ax.annotate(text, (week.index[-1], height), xytext=(shift, 0), textcoords="offset points",
                            va="center", fontsize=size, color=color, annotation_clip=False)
        ax.set_title(period, loc="left", fontsize=14, color=INK, pad=8)
        ax.grid(axis="y", color=GRID, lw=1)
        style(ax)
        ax.set_ylim(0, 36)
        ax.set_yticks([0, 10, 20, 30], ["$0", "$10m", "$20m", "$30m"])
        ax.margins(x=0.01)
        years = range(money.index[0].year + (period == "2005 to 2017"), money.index[-1].year + 1,
                      3 if period == "2005 to 2017" else 2)
        ax.set_xticks([pd.Timestamp(y, 1, 1) for y in years], [str(y) for y in years])
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(n) for n in NAMES]
    fig.legend([handles[k] for k in order], NAMES, loc="upper left", bbox_to_anchor=(0.055, 0.925), ncol=4,
               frameon=False, fontsize=12, labelcolor=INK, handlelength=1.4, columnspacing=1.8)
    fig.text(0.06, 0.94, "What $10 million became, after trading costs", fontsize=17, color=INK, weight="bold")
    fig.subplots_adjust(left=0.065, right=0.915, top=0.755, bottom=0.08, wspace=0.24)
    save(fig, "growth.png")


def walk_forward_picture(plt) -> None:
    from engine.walkforward import windows
    fig, ax = plt.subplots(figsize=(11, 4.3))
    first = windows("2025-12")
    rows, zero = 5, first[0].train[0]
    at = lambda month: (month - zero).n
    parts = (("train", "Train, 36 months", "#cfcfcf"), ("validate", "Validate, 12 months", "#b3a5f0"),
             ("test", "Test, 2 months: only these count", "#6a4ce2"))
    for r, w in enumerate(first[:rows]):
        for key, label, color in parts:
            a, b = getattr(w, key)
            ax.barh(r, (b - a).n + 1 - 0.2, left=at(a) + 0.1, height=0.52, color=color, label=label if r == 0 else None)
        ax.text(at(w.test[1]) + 1.6, r, f"{w.test[0].strftime('%b')} to {w.test[1].strftime('%b %Y')}",
                va="center", fontsize=12, color=INK, bbox=dict(facecolor=PAGE, edgecolor="none", pad=2))
    ax.annotate("1 month skipped", (at(first[0].validate[1]) + 1.5, -0.27), xytext=(at(first[0].validate[1]) + 1.5, -0.95),
                ha="center", fontsize=12, color=QUIET, bbox=dict(facecolor=PAGE, edgecolor="none", pad=2), arrowprops=dict(arrowstyle="-", color=QUIET, lw=1))
    ax.text(0.1, rows - 0.05, f"... and so on, {len(first)} times, until December 2025", fontsize=12, color=QUIET, va="center",
            bbox=dict(facecolor=PAGE, edgecolor="none", pad=2))
    ax.set_ylim(rows + 0.35, -1.25)
    ax.set_xlim(-0.5, 71)
    years = range(2002, 2007)
    ax.set_xticks([at(pd.Period(f"{y}-01", "M")) for y in years], [str(y) for y in years])
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID, lw=1)
    style(ax)
    fig.text(0.03, 0.925, "How the walk-forward moves through time", fontsize=17, color=INK, weight="bold")
    fig.legend(loc="upper left", bbox_to_anchor=(0.022, 0.91), ncol=3, frameon=False, fontsize=12, labelcolor=INK,
               handlelength=1.0, handleheight=0.9, columnspacing=1.8)
    fig.subplots_adjust(left=0.03, right=0.985, top=0.83, bottom=0.09)
    save(fig, "walk_forward.png")


def luck_picture(plt, daily: pd.DataFrame) -> None:
    from run_crsp_checks import resampled_sums
    d = daily[daily.period == "2018 to 2025"]
    lead = (np.log1p(d["Momentum"]) - np.log1p(d["S&P 500"])).to_numpy()
    yearly = lambda s: np.expm1(s * 252 / len(lead)) * 100
    chance, real = yearly(resampled_sums(lead - lead.mean())), yearly(lead.sum())
    share = (chance >= real).mean()
    fig, ax = plt.subplots(figsize=(11, 4.6))
    step = 1.0
    edges = real + step * np.arange(np.floor((chance.min() - real) / step), np.ceil((chance.max() - real) / step) + 1)
    count, _ = np.histogram(chance, edges)
    left = edges[:-1]
    ahead = left >= real - 1e-9
    for mask, color, label in ((~ahead, "#c9c9c9", "Chance did worse"),
                               (ahead, "#257de0", f"Chance did as well or better: {share:.0%} of 5,000 tries")):
        ax.bar(left[mask], count[mask], width=step * 0.88, align="edge", color=color, label=label)
    ax.axvline(real, color=QUIET, lw=1.5, ls=(0, (6, 4)))
    ax.text(real + 0.5, count.max() * 1.1, f"Momentum's real lead: {real:+.1f}% a year", fontsize=12, color=INK, va="center")
    ax.set_ylim(0, count.max() * 1.18)
    ax.set_xlim(-21, 21)
    ax.set_xticks([-20, -10, 0, 10, 20], ["-20%", "-10%", "0%", "+10%", "+20%"])
    ax.set_yticks([])
    ax.set_xlabel("Lead over the S&P 500, per year", fontsize=12, color=QUIET, labelpad=8)
    style(ax)
    fig.text(0.03, 0.925, "Could luck explain momentum's lead from 2018 to 2025?", fontsize=17,
             color=INK, weight="bold")
    fig.legend(loc="upper left", bbox_to_anchor=(0.022, 0.91), ncol=2, frameon=False, fontsize=12, labelcolor=INK,
               handlelength=1.0, handleheight=0.9, columnspacing=1.8)
    fig.subplots_adjust(left=0.03, right=0.985, top=0.81, bottom=0.16)
    save(fig, "luck.png")
    print(f"chance did as well: {share:.1%}, real lead {real:+.2f}%")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fresh", action="store_true", help="work the daily returns out again (needs the CRSP data)")
    if p.parse_args().fresh or not SAVED.exists():
        SAVED.parent.mkdir(parents=True, exist_ok=True)
        work_out().to_parquet(SAVED)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    daily = pd.read_parquet(SAVED)
    for period, d in daily.groupby("period"):
        print(period, {n: f"${10 * (1 + d[n]).prod():.1f}m" for n in NAMES})
    growth(plt, daily)
    walk_forward_picture(plt)
    luck_picture(plt, daily)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
