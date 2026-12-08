"""Figures and tables for the manuscript (static PNG + CSV/Markdown)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .metrics import drawdown_series

# Validated categorical palette (fixed order) + text inks
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {  # colour follows the entity, everywhere in the paper and the app
    "AI-Ensemble": SERIES[0],
    "PPK 70/30": SERIES[1],
    "MV-Historical": SERIES[2],
    "Equal weight (1/N)": SERIES[3],
    "60/40": SERIES[4],
    "AI-MLP": SERIES[5],
    "AI-Ensemble (PPK risk)": SERIES[6],
    "MV-Historical (PPK risk)": SERIES[2],
}
ASSET_COLOR = {"PL_EQ": SERIES[7], "GL_EQ": SERIES[0], "PL_BOND": SERIES[2], "GOLD": SERIES[3], "CASH": "#bdbdbd"}
REGIME_COLOR = ["#84b9f3", "#f2a600", "#ec4647"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 2.0,
})


def _save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / name)
    plt.close(fig)


def _direct_label(ax, s: pd.Series, name: str, color: str, dy: float = 0.0):
    ax.annotate(name, (s.index[-1], s.iloc[-1]), xytext=(6, dy), textcoords="offset points",
                color=TEXT, fontsize=9, va="center")
    ax.plot(s.index[-1], s.iloc[-1], "o", color=color, ms=4)


def fig_cumulative(bts: dict, keys: list[str]):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k in keys:
        w = (1 + bts[k]["net"]).cumprod() * 100
        w = pd.concat([pd.Series([100.0], index=[w.index[0] - pd.offsets.MonthEnd(1)]), w])
        ax.plot(w.index, w.values, color=COLOR[k], label=f"{k}: PLN {w.iloc[-1]:.0f}",
                lw=2.6 if k.startswith("AI-Ensemble") else 1.8)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([100, 125, 150, 200, 250, 300])
    ax.set_ylabel("Wealth, PLN 100 invested (log scale)")
    ax.set_title("Cumulative net-of-cost wealth, Jan 2016 - Oct 2026", loc="left", color=TEXT)
    ax.legend(loc="upper left", fontsize=8, title="Final value", title_fontsize=8)
    _save(fig, "fig1_cumulative_wealth.png")


def fig_drawdowns(bts: dict, keys: list[str]):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for k in keys:
        dd = drawdown_series(bts[k]["net"]) * 100
        ax.plot(dd.index, dd.values, color=COLOR[k], label=f"{k} (max {dd.min():.1f}%)")
    ax.set_ylabel("Drawdown (%)")
    ax.set_title("Drawdowns from previous peak", loc="left", color=TEXT)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, ncol=2)
    _save(fig, "fig2_drawdowns.png")


def fig_weights(w: pd.DataFrame, title: str, name: str):
    w = w.copy()
    w["CASH"] = 1 - w.sum(axis=1)
    w.index = w.index + pd.offsets.MonthEnd(1)  # show the month the weights are held
    fig, ax = plt.subplots(figsize=(8, 3.4))
    cols = ["PL_EQ", "GL_EQ", "PL_BOND", "GOLD", "CASH"]
    ax.stackplot(w.index, *[w[c].values * 100 for c in cols], colors=[ASSET_COLOR[c] for c in cols],
                 labels=[C.ASSET_LABELS[c] for c in cols], edgecolor="white", linewidth=0.6)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Portfolio weight (%)")
    ax.set_title(title, loc="left", color=TEXT)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5, fontsize=8)
    _save(fig, name)


def fig_regimes(regimes: pd.DataFrame, state: pd.DataFrame, names: list[str]):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True, gridspec_kw={"height_ratios": [2, 1.2]})
    p = regimes * 100
    ax1.stackplot(p.index, *[p[c].values for c in p.columns], colors=REGIME_COLOR, labels=names,
                  edgecolor="white", linewidth=0.6)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Regime probability (%)")
    ax1.set_title("Out-of-sample market regimes (Gaussian mixture, re-estimated yearly)", loc="left", color=TEXT)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=3, fontsize=8)
    ax1.set_title("Out-of-sample market regimes (Gaussian mixture, re-estimated yearly)",
                  loc="left", color=TEXT, pad=24)
    v = state["vix"].loc[p.index]
    ax2.plot(v.index, v.values, color=TEXT2, lw=1.5)
    ax2.set_ylabel("VIX")
    for ev, d in [("COVID", "2020-03-31"), ("Ukraine war", "2022-02-28")]:
        for ax in (ax1, ax2):
            ax.axvline(pd.Timestamp(d), color=TEXT2, lw=0.8, ls="--")
        ax2.annotate(ev, (pd.Timestamp(d), v.max() * 0.9), xytext=(4, 0), textcoords="offset points",
                     fontsize=8, color=TEXT)
    _save(fig, "fig4_regimes.png")


def fig_importance(imp: pd.DataFrame, top: int = 12):
    s = imp.iloc[:top, 0][::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(s.index, s.values, color=SERIES[0], height=0.6)
    for y, v in enumerate(s.values):
        ax.annotate(f"{v:.2f}", (v, y), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_xlabel("Increase in out-of-sample MSE when permuted (%)")
    ax.set_title("What drives the AI-Ensemble forecasts (permutation importance)", loc="left", color=TEXT)
    ax.grid(axis="y", visible=False)
    _save(fig, "fig5_feature_importance.png")


def fig_cost_sensitivity(tab: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for k in tab.columns:
        ax.plot(tab.index, tab[k].values, marker="o", ms=5, color=COLOR.get(k, TEXT2), label=k)
    ax.set_xlabel("One-way transaction cost (bp per unit turnover)")
    ax.set_ylabel("Net Sharpe ratio")
    ax.set_title("Sensitivity of net Sharpe ratios to trading costs", loc="left", color=TEXT)
    ax.legend(fontsize=8)
    _save(fig, "fig6_cost_sensitivity.png")


def save_table(df: pd.DataFrame, name: str, floatfmt: str = ".2f"):
    C.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLES / f"{name}.csv")
    (C.TABLES / f"{name}.md").write_text(df.to_markdown(floatfmt=floatfmt) + "\n")
