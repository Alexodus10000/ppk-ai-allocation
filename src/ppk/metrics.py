"""Financial performance metrics and statistical tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def drawdown_series(r: pd.Series) -> pd.Series:
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax() - 1


def sharpe(r: pd.Series, rf: pd.Series) -> float:
    ex = r - rf
    return float(ex.mean() / ex.std() * np.sqrt(12)) if ex.std() > 0 else np.nan


def performance(bt: pd.DataFrame, col: str = "net") -> dict:
    r, rf = bt[col], bt["cash"]
    ex = r - rf
    n_years = len(r) / 12
    cagr = (1 + r).prod() ** (1 / n_years) - 1
    downside = np.sqrt(np.mean(np.minimum(ex, 0) ** 2)) * np.sqrt(12)
    mdd = max_drawdown(r)
    q = r.quantile(0.05)
    return {
        "CAGR (%)": 100 * cagr,
        "Vol (%)": 100 * r.std() * np.sqrt(12),
        "Sharpe": sharpe(r, rf),
        "Sortino": ex.mean() * 12 / downside if downside > 0 else np.nan,
        "Max DD (%)": 100 * mdd,
        "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "CVaR 5% (m, %)": 100 * r[r <= q].mean(),
        "Turnover (ann.)": bt["turnover"].mean() * 12,
        "Cost drag (bp/yr)": bt["cost"].mean() * 12 * 1e4,
    }


def performance_table(bts: dict[str, pd.DataFrame], col: str = "net") -> pd.DataFrame:
    return pd.DataFrame({k: performance(v, col) for k, v in bts.items()}).T


def stationary_bootstrap_idx(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis & Romano (1994) stationary bootstrap indices."""
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    p = 1.0 / mean_block
    for i in range(1, n):
        idx[i] = rng.integers(n) if rng.random() < p else (idx[i - 1] + 1) % n
    return idx


def sharpe_diff_test(bt_a: pd.DataFrame, bt_b: pd.DataFrame, n_boot: int = 5000,
                     mean_block: float = 6.0, seed: int = C.SEED) -> dict:
    """Test H0: Sharpe(a) <= Sharpe(b) with a paired, centred stationary bootstrap."""
    ea = (bt_a["net"] - bt_a["cash"]).values
    eb = (bt_b["net"] - bt_b["cash"]).values
    sr = lambda x: x.mean() / x.std() * np.sqrt(12)
    d_hat = sr(ea) - sr(eb)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        j = stationary_bootstrap_idx(len(ea), mean_block, rng)
        diffs[i] = sr(ea[j]) - sr(eb[j])
    p = float(np.mean(diffs - d_hat >= d_hat))
    lo, hi = np.percentile(diffs, [5, 95])
    return {"Sharpe diff": d_hat, "90% CI low": lo, "90% CI high": hi, "p-value (one-sided)": p}
