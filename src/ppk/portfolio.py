"""Portfolio construction, benchmark rules and the cost-aware backtest.

Weights are chosen at month-end ``t`` with information up to ``t`` and earn the
returns of month ``t+1``. Whatever is not invested in the four risky assets is
held in cash (WIBOR 3M). All portfolios are long-only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from . import config as C

A = C.ASSETS
_IDX = {a: i for i, a in enumerate(A)}


# --------------------------------------------------------------------------- optimiser
def covariance(excess: pd.DataFrame, t: pd.Timestamp, window: int = C.COV_WINDOW) -> np.ndarray:
    """Ledoit-Wolf shrunk covariance of monthly excess returns over the trailing window up to ``t``."""
    hist = excess.loc[:t].tail(window).dropna()
    return LedoitWolf().fit(hist.values).covariance_


def mean_variance(mu: np.ndarray, sigma: np.ndarray, w_prev: np.ndarray,
                  gamma: float = C.RISK_AVERSION, tau: float = C.TURNOVER_PENALTY) -> np.ndarray:
    """max_w  w'mu - gamma/2 w'Sigma w - tau ||w - w_prev||^2

    subject to 0 <= w_i <= MAX_ASSET_WEIGHT, w_gold <= MAX_GOLD_WEIGHT,
    w_PL_EQ + w_GL_EQ <= MAX_EQUITY_WEIGHT and sum(w) <= 1 (rest in cash).
    """
    n = len(mu)

    def obj(w):
        d = w - w_prev
        return -(w @ mu - 0.5 * gamma * w @ sigma @ w - tau * d @ d)

    def grad(w):
        return -(mu - gamma * sigma @ w - 2 * tau * (w - w_prev))

    eq_idx = [_IDX[a] for a in C.EQUITY_ASSETS]
    cons = [
        {"type": "ineq", "fun": lambda w: 1.0 - w.sum(), "jac": lambda w: -np.ones(n)},
        {"type": "ineq", "fun": lambda w: C.MAX_EQUITY_WEIGHT - w[eq_idx].sum(),
         "jac": lambda w: -np.isin(np.arange(n), eq_idx).astype(float)},
    ]
    bounds = [(0.0, C.MAX_GOLD_WEIGHT if a == "GOLD" else C.MAX_ASSET_WEIGHT) for a in A]
    x0 = np.clip(w_prev, 0, None)
    res = minimize(obj, x0, jac=grad, bounds=bounds, constraints=cons, method="SLSQP",
                   options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0.0, None)
    return w / max(1.0, w.sum())


def optimised_weights(mu: pd.DataFrame, excess: pd.DataFrame, gamma: float = C.RISK_AVERSION,
                      tau: float = C.TURNOVER_PENALTY) -> pd.DataFrame:
    """Sequentially optimised weights for each decision date in ``mu`` (date x asset)."""
    w_prev = np.zeros(len(A))
    out = {}
    for t in mu.index:
        w = mean_variance(mu.loc[t, A].values, covariance(excess, t), w_prev, gamma, tau)
        out[t] = w
        w_prev = w
    return pd.DataFrame.from_dict(out, orient="index", columns=A)


def max_return_risk_budget(mu: np.ndarray, sigma: np.ndarray, w_prev: np.ndarray, var_cap: float,
                           tau: float = C.TURNOVER_PENALTY) -> np.ndarray:
    """max_w  w'mu - tau ||w - w_prev||^2   subject to  w'Sigma w <= var_cap

    and the same long-only diversification limits as ``mean_variance``. The risk budget replaces
    the risk-aversion parameter: the portfolio may never be riskier (ex ante) than ``var_cap``.
    """
    n = len(mu)

    def obj(w):
        d = w - w_prev
        return -(w @ mu - tau * d @ d)

    def grad(w):
        return -(mu - 2 * tau * (w - w_prev))

    eq_idx = [_IDX[a] for a in C.EQUITY_ASSETS]
    cons = [
        {"type": "ineq", "fun": lambda w: 1.0 - w.sum(), "jac": lambda w: -np.ones(n)},
        {"type": "ineq", "fun": lambda w: C.MAX_EQUITY_WEIGHT - w[eq_idx].sum(),
         "jac": lambda w: -np.isin(np.arange(n), eq_idx).astype(float)},
        {"type": "ineq", "fun": lambda w: var_cap - w @ sigma @ w, "jac": lambda w: -2 * sigma @ w},
    ]
    bounds = [(0.0, C.MAX_GOLD_WEIGHT if a == "GOLD" else C.MAX_ASSET_WEIGHT) for a in A]
    x0 = np.clip(w_prev, 0, None) if w_prev.sum() > 0 else np.full(n, 0.2)
    res = minimize(obj, x0, jac=grad, bounds=bounds, constraints=cons, method="SLSQP",
                   options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0.0, None)
    return w / max(1.0, w.sum())


def risk_budget_weights(mu: pd.DataFrame, excess: pd.DataFrame, bench: str = C.RISK_BUDGET_BENCHMARK,
                        vol_fraction: float = 1.0, tau: float = C.TURNOVER_PENALTY) -> pd.DataFrame:
    """Highest-forecast-return portfolio whose ex-ante volatility is at most ``vol_fraction`` times
    that of the static benchmark ``bench``, both measured with the covariance known at each date."""
    wb = np.array([STATIC[bench][a] for a in A])
    w_prev = np.zeros(len(A))
    out = {}
    for t in mu.index:
        sig = covariance(excess, t)
        w = max_return_risk_budget(mu.loc[t, A].values, sig, w_prev, vol_fraction ** 2 * wb @ sig @ wb, tau)
        out[t] = w
        w_prev = w
    return pd.DataFrame.from_dict(out, orient="index", columns=A)


def ex_ante_vol(w: pd.DataFrame, excess: pd.DataFrame, bench: str = C.RISK_BUDGET_BENCHMARK) -> pd.DataFrame:
    """Annualised ex-ante volatility of ``w`` and of the static benchmark at each decision date."""
    wb = np.array([STATIC[bench][a] for a in A])
    rows = {}
    for t in w.index:
        sig = covariance(excess, t)
        x = w.loc[t, A].values
        rows[t] = {"portfolio": np.sqrt(12 * x @ sig @ x), "benchmark": np.sqrt(12 * wb @ sig @ wb)}
    return pd.DataFrame.from_dict(rows, orient="index")


# --------------------------------------------------------------------------- benchmarks
STATIC = {
    # Stylised long-dated PPK fund: equity share within the statutory 60-80% band,
    # with a home bias towards Polish equities; the debt part in Polish government bonds.
    "PPK 70/30": {"PL_EQ": 0.40, "GL_EQ": 0.30, "PL_BOND": 0.30, "GOLD": 0.0},
    "60/40": {"PL_EQ": 0.30, "GL_EQ": 0.30, "PL_BOND": 0.40, "GOLD": 0.0},
    "Equal weight (1/N)": {a: 0.25 for a in A},
}


def benchmark_weights(dates: pd.DatetimeIndex, returns: pd.DataFrame, cash: pd.Series) -> dict[str, pd.DataFrame]:
    out = {"Cash (WIBOR)": pd.DataFrame(0.0, index=dates, columns=A)}
    for name, w in STATIC.items():
        out[name] = pd.DataFrame([w] * len(dates), index=dates)[A]

    # Risk parity (naive): inverse trailing 12-month volatility across the risky assets.
    vol = returns.rolling(12).std()
    inv = 1.0 / vol.loc[dates]
    out["Risk parity"] = inv.div(inv.sum(axis=1), axis=0)[A]

    # Time-series momentum filter on the PPK mix: hold an asset only if its trailing
    # 12-month return beats cash over the same period, otherwise move that sleeve to cash.
    logp = np.log1p(returns).cumsum()
    mom = np.expm1(logp - logp.shift(12))
    cash12 = np.expm1(np.log1p(cash).rolling(12).sum())
    on = mom.gt(cash12, axis=0).loc[dates]
    ppk = pd.Series(STATIC["PPK 70/30"])[A]
    out["Trend-filtered PPK"] = on.astype(float).mul(ppk, axis=1)
    return out


def vol_managed_weights(dates: pd.DatetimeIndex, excess: pd.DataFrame, bench: str = "PPK 70/30",
                        lam: float = 0.94) -> pd.DataFrame:
    """Classical volatility management (Moreira & Muir, 2017) of a static benchmark.

    Risk is forecast with an EWMA (RiskMetrics, an integrated GARCH(1,1)) covariance of monthly
    excess returns. Each month the benchmark is scaled by min(1, average forecast volatility so far /
    current forecast volatility), with the rest in cash: it holds the benchmark in normal times and
    cuts risk when volatility is forecast to be high. Only data up to each date are used.
    """
    wb = np.array([STATIC[bench][a] for a in A])
    x = excess[A].dropna()
    S = x.iloc[:12].cov().values
    vols = {}
    for t, row in x.iloc[12:].iterrows():
        S = lam * S + (1 - lam) * np.outer(row.values, row.values)
        vols[t] = np.sqrt(wb @ S @ wb)
    vol = pd.Series(vols)
    scale = (vol.expanding().mean() / vol).clip(upper=1.0)
    return pd.DataFrame(np.outer(scale.reindex(dates).values, wb), index=dates, columns=A)


# --------------------------------------------------------------------------- backtest
def backtest(weights: pd.DataFrame, returns: pd.DataFrame, cash: pd.Series,
             cost_bps: float = C.COST_BPS) -> pd.DataFrame:
    """Monthly backtest net of proportional transaction costs.

    ``weights.loc[t]`` is held over month ``t+1``. Turnover at ``t`` is measured
    against the weights drifted by month-``t`` returns, so it reflects the trades
    actually needed. The first allocation is assumed costless for every strategy.
    """
    dates = weights.index
    nxt = returns.shift(-1).loc[dates, A]
    cash_nxt = cash.shift(-1).loc[dates]
    valid = nxt.notna().all(axis=1)
    w, nxt, cash_nxt = weights[valid], nxt[valid], cash_nxt[valid]

    gross = (w * nxt).sum(axis=1) + (1 - w.sum(axis=1)) * cash_nxt

    # Weights at the end of the holding month after price drift
    drift = w * (1 + nxt)
    drift = drift.div(1 + gross, axis=0)
    prev = drift.shift(1)
    prev.iloc[0] = w.iloc[0]
    turnover = (w - prev).abs().sum(axis=1)
    cost = turnover * cost_bps / 1e4
    net = gross - cost

    out = pd.DataFrame({"gross": gross, "net": net, "cash": cash_nxt, "turnover": turnover, "cost": cost})
    out.index = out.index + pd.offsets.MonthEnd(1)  # label each return by the month it is earned
    return out
