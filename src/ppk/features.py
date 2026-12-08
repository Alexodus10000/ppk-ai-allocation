"""Feature engineering.

All features dated ``t`` use only information available at the close of month
``t``. The target dated ``t`` is the *next* month's excess return
(``r_{t+1} - cash_{t+1}``), so a model trained on rows up to ``t`` never sees a
return realised after ``t``.

Look-ahead safeguard for yields: the FRED/OECD yields are monthly *averages*.
Averaging induces spurious first-order autocorrelation in yield changes
(Working, 1960), which would make bond returns look predictable. Every
yield-based feature (and the bond's own return history) is therefore lagged one
extra month.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

ASSET_FEATURES = ["mom_1", "mom_3", "mom_12", "vol_6", "vol_12", "dd_12"]
MARKET_FEATURES = [
    "vix", "d_vix", "rv_pleq_1m", "usdpln_1m", "usdpln_3m", "eurpln_1m",
    "pl10y", "d_pl10y", "term_spread", "pl_us_spread", "d_wibor",
]
# Variables used by the unsupervised regime model (market-wide stress / rates state)
REGIME_FEATURES = ["vix", "rv_pleq_1m", "usdpln_3m", "d_pl10y", "term_spread"]
ASSET_DUMMIES = [f"is_{a}" for a in C.ASSETS]


def _asset_block(returns: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per-asset price-based features, each a (date x asset) frame."""
    r = returns
    logp = np.log1p(r).cumsum()
    price = np.exp(logp)
    feats = {
        "mom_1": r,
        "mom_3": np.expm1(logp - logp.shift(3)),
        "mom_12": np.expm1(logp - logp.shift(12)),
        "vol_6": r.rolling(6).std() * np.sqrt(12),
        "vol_12": r.rolling(12).std() * np.sqrt(12),
        "dd_12": price / price.rolling(12).max() - 1.0,
    }
    # Bond returns are built from averaged yields -> lag its own history by one more month.
    for k in feats:
        feats[k] = feats[k].copy()
        feats[k]["PL_BOND"] = feats[k]["PL_BOND"].shift(1)
    return feats


def market_state(data: dict) -> pd.DataFrame:
    """Market-wide state variables observable at month-end ``t``."""
    m = data["market"]
    daily = data["daily_pln"]
    out = pd.DataFrame(index=m.index)
    out["vix"] = m["VIX"]
    out["d_vix"] = m["VIX"].diff()
    # Realised volatility of Polish equities (in PLN) over the last month, from daily data.
    dret = np.log(daily["PL_EQ"]).diff()
    out["rv_pleq_1m"] = dret.resample("ME").std() * np.sqrt(252)
    out["usdpln_1m"] = np.log(m["USDPLN"]).diff()
    out["usdpln_3m"] = np.log(m["USDPLN"]).diff(3)
    out["eurpln_1m"] = np.log(m["EURPLN"]).diff()
    # Yield-based features: lagged one extra month (averaged data, see module docstring).
    out["pl10y"] = m["PL10Y"].shift(1)
    out["d_pl10y"] = m["PL10Y"].diff().shift(1)
    out["term_spread"] = (m["PL10Y"] - m["PL3M"]).shift(1)
    out["pl_us_spread"] = (m["PL10Y"] - m["US10Y"]).shift(1)
    out["d_wibor"] = m["PL3M"].diff(3).shift(1)
    return out


def build_panel(data: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stack features into a (date, asset) panel.

    Returns
    -------
    panel : DataFrame indexed by (date, asset) with feature columns and the
        column ``target`` (next-month excess return, NaN for the last month).
    state : market-state frame indexed by date (used by the regime model).
    """
    returns, cash = data["returns"], data["cash"]
    excess_next = returns.sub(cash, axis=0).shift(-1)
    asset_f = _asset_block(returns)
    state = market_state(data).reindex(returns.index)

    rows = []
    for a in C.ASSETS:
        df = pd.DataFrame({k: v[a] for k, v in asset_f.items()}, index=returns.index)
        df = df.join(state[MARKET_FEATURES])
        for b in C.ASSETS:
            df[f"is_{b}"] = float(a == b)
        df["target"] = excess_next[a]
        df["asset"] = a
        rows.append(df)
    panel = pd.concat(rows).reset_index().rename(columns={"index": "date"})
    panel = panel.set_index(["date", "asset"]).sort_index()

    # Drop the warm-up period where look-back features are not yet defined.
    feature_cols = ASSET_FEATURES + MARKET_FEATURES
    panel = panel.dropna(subset=feature_cols)
    return panel, state


def feature_columns(n_regimes: int = C.N_REGIMES) -> list[str]:
    return ASSET_FEATURES + MARKET_FEATURES + [f"regime_{k}" for k in range(n_regimes)] + ASSET_DUMMIES
