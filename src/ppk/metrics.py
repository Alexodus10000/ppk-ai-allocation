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


# --- Forecast-accuracy and selection-bias tests (Lecture 5) -------------------------------------

def newey_west_var(x: np.ndarray, lags: int | None = None) -> float:
    """Newey-West (1987) long-run variance of a series (Bartlett kernel)."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    v = x @ x / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (x[k:] @ x[:-k]) / n
    return float(v)


def diebold_mariano(loss_bench: np.ndarray, loss_model: np.ndarray, h: int = 1,
                    lags: int | None = None) -> dict:
    """Diebold-Mariano (1995) test of equal forecast accuracy, with the Harvey, Leybourne and
    Newbold (1997) small-sample correction and a Newey-West variance.

    d_t = loss_bench - loss_model, so a positive statistic means the model is more accurate.
    H0: the model is not more accurate than the benchmark (one-sided p-value, t with T-1 df).
    """
    from scipy import stats

    d = np.asarray(loss_bench, float) - np.asarray(loss_model, float)
    n = len(d)
    var = newey_west_var(d, lags)
    if var <= 0:
        return {"DM stat": np.nan, "p-value (one-sided)": np.nan}
    dm = d.mean() / np.sqrt(var / n)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return {"DM stat": float(dm), "p-value (one-sided)": float(1 - stats.t.cdf(dm, df=n - 1))}


def probabilistic_sharpe(excess: np.ndarray, sr_benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe ratio (Bailey & Lopez de Prado, 2012): P(true SR > sr_benchmark),
    allowing for skewness and fat tails. Sharpe ratios are per period (monthly), not annualised."""
    from scipy import stats

    x = np.asarray(excess, float)
    n = len(x)
    sr = x.mean() / x.std(ddof=1)
    g3 = stats.skew(x)
    g4 = stats.kurtosis(x, fisher=False)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf((sr - sr_benchmark) * np.sqrt(n - 1) / denom))


def expected_max_sharpe(trial_sharpes: np.ndarray) -> float:
    """Expected maximum Sharpe ratio among N trials with no skill (Bailey & Lopez de Prado, 2014)."""
    from scipy import stats

    srs = np.asarray(trial_sharpes, float)
    n = len(srs)
    if n < 2:
        return 0.0
    euler = 0.5772156649
    z1 = stats.norm.ppf(1 - 1 / n)
    z2 = stats.norm.ppf(1 - 1 / (n * np.e))
    return float(np.std(srs, ddof=1) * ((1 - euler) * z1 + euler * z2))


def deflated_sharpe_table(bts: dict[str, pd.DataFrame], trials: list[str]) -> pd.DataFrame:
    """Probabilistic and deflated Sharpe ratios for every strategy in `trials`.

    The deflated Sharpe ratio is the probabilistic Sharpe ratio measured against the Sharpe
    ratio that the best of the N strategies tried would reach by luck alone.
    """
    ex = {k: (bts[k]["net"] - bts[k]["cash"]).values for k in trials}
    sr_m = np.array([x.mean() / x.std(ddof=1) for x in ex.values()])
    sr0 = expected_max_sharpe(sr_m)
    rows = {}
    for k, x in ex.items():
        rows[k] = {
            "Sharpe (ann.)": x.mean() / x.std(ddof=1) * np.sqrt(12),
            "PSR vs 0": probabilistic_sharpe(x, 0.0),
            "Luck hurdle (ann.)": sr0 * np.sqrt(12),
            "DSR": probabilistic_sharpe(x, sr0),
        }
    return pd.DataFrame(rows).T


def savings_value(monthly_returns: pd.Series, monthly: float) -> float:
    """Final value of paying ``monthly`` in at the start of every month and earning that month's return."""
    bal = 0.0
    for r in monthly_returns.values:
        bal = (bal + monthly) * (1.0 + r)
    return bal


def paid_in_today_money(dates: pd.DatetimeIndex, monthly: float, prices: pd.Series) -> float:
    """Sum of the monthly payments re-expressed in the price level of the last month.

    A payment at the start of month ``t`` is valued at the price level of month ``t-1``.
    """
    p = prices.reindex(dates.union(dates - pd.offsets.MonthEnd(1))).ffill()
    start_prices = p.reindex(dates - pd.offsets.MonthEnd(1)).values
    return float(np.sum(monthly * p.loc[dates[-1]] / start_prices))
