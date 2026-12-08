"""Data acquisition and cleaning.

Raw downloads are cached in ``data/raw`` and committed to the repository, so the
study reproduces exactly even if a vendor later revises or removes a series.
Pass ``refresh=True`` to download again.

Timing convention used throughout the project
---------------------------------------------
* Every monthly series is indexed by the month-end date ``t``.
* ``returns.loc[t]`` is the return earned *during* month ``t``
  (from the close of ``t-1`` to the close of ``t``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------- download
def _download_yahoo(refresh: bool) -> pd.DataFrame:
    path = C.DATA_RAW / "yahoo_daily_close.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import yfinance as yf

    frames = {}
    for name, ticker in C.YAHOO_TICKERS.items():
        df = yf.download(ticker, start=C.DOWNLOAD_START, progress=False, auto_adjust=True)
        if df.empty:
            raise RuntimeError(f"Yahoo returned no data for {ticker}")
        close = df["Close"]
        if isinstance(close, pd.DataFrame):  # yfinance returns MultiIndex columns
            close = close.iloc[:, 0]
        frames[name] = close.rename(name)
    out = pd.concat(frames.values(), axis=1).sort_index()
    out.index.name = "date"
    C.DATA_RAW.mkdir(parents=True, exist_ok=True)
    out.to_csv(path)
    return out


def _download_fred(refresh: bool) -> pd.DataFrame:
    path = C.DATA_RAW / "fred_monthly.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import pandas_datareader.data as web

    out = web.DataReader(list(C.FRED_SERIES.values()), "fred", C.DOWNLOAD_START)
    out = out.rename(columns={v: k for k, v in C.FRED_SERIES.items()})
    out.index.name = "date"
    C.DATA_RAW.mkdir(parents=True, exist_ok=True)
    out.to_csv(path)
    return out


def load_hicp(refresh: bool = False) -> pd.Series:
    """Polish harmonised consumer price index (Eurostat, 2025 = 100), month-end dated.

    Used only to express the savings illustration in today's money; it does not enter any model.
    """
    path = C.DATA_RAW / "hicp_pl.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    import json
    import urllib.request

    with urllib.request.urlopen(C.HICP_URL, timeout=60) as f:
        js = json.load(f)
    pos = {v: k for k, v in js["dimension"]["time"]["category"]["index"].items()}
    s = pd.Series({pd.Period(pos[int(k)], "M").to_timestamp("M"): v for k, v in js["value"].items()},
                  name="HICP_PL").sort_index()
    s.index.name = "date"
    C.DATA_RAW.mkdir(parents=True, exist_ok=True)
    s.to_csv(path)
    return s


# --------------------------------------------------------------------------- build
def build_monthly(refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Return monthly PLN asset returns, cash returns and market-state variables.

    Returns
    -------
    dict with keys
        ``returns``  month-t total returns of the four risky assets in PLN
        ``cash``     month-t return of cash (WIBOR 3M known at the start of the month)
        ``market``   month-end market-state variables (levels and yields)
        ``daily``    cleaned daily closes (used for realised-volatility features)
    """
    return assemble(_download_yahoo(refresh), _download_fred(refresh))


def assemble(daily: pd.DataFrame, fred: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Turn raw daily closes and FRED yields into the monthly dataset (see ``build_monthly``).

    ``daily`` needs the columns EPOL (home equity ETF, USD), ACWI, GLD, USDPLN (home currency per
    USD), EURPLN (a second exchange rate) and VIX; ``fred`` needs PL10Y, PL3M and US10Y. The
    external-validation markets (``external.py``) pass their own series under these names.
    """
    # ---- daily cleaning: business days only, forward-fill short holiday gaps (max 5 days).
    daily = daily.sort_index()
    daily = daily[daily.index.dayofweek < 5]
    daily = daily.ffill(limit=5)

    # ---- convert USD ETFs to PLN (an unhedged Polish investor's perspective)
    pln = pd.DataFrame(index=daily.index)
    pln["PL_EQ"] = daily["EPOL"] * daily["USDPLN"]
    pln["GL_EQ"] = daily["ACWI"] * daily["USDPLN"]
    pln["GOLD"] = daily["GLD"] * daily["USDPLN"]

    month_end = pln.resample("ME").last()
    rets = month_end.pct_change(fill_method=None)

    # ---- FRED: monthly averages dated on the 1st -> move to the month-end of the same month
    fred = fred.copy()
    fred.index = fred.index + pd.offsets.MonthEnd(0)
    fred = fred.resample("ME").last()

    # Synthetic Polish government bond total return (duration-convexity approximation):
    # carry from last month's yield + price change from the yield move.
    y = fred["PL10Y"] / 100.0
    dy = y.diff()
    rets["PL_BOND"] = y.shift(1) / 12.0 - C.BOND_DURATION * dy + 0.5 * C.BOND_CONVEXITY * dy**2

    # Cash earns the 3M WIBOR observed at the start of the month (known ex ante).
    cash = (fred["PL3M"] / 100.0 / 12.0).shift(1).rename("CASH")

    # ---- market-state variables at month-end
    m_daily = daily[["USDPLN", "EURPLN", "VIX"]].resample("ME").last()
    market = pd.concat([m_daily, fred], axis=1)

    # ---- align and trim to the common sample
    rets = rets[C.ASSETS]
    first = rets.dropna().index.min()
    idx = rets.loc[first:C.SAMPLE_END].index
    out = {
        "returns": rets.reindex(idx),
        "cash": cash.reindex(idx),
        "market": market.reindex(market.index[market.index <= C.SAMPLE_END]),
        "daily": daily.loc[: C.SAMPLE_END],
        "daily_pln": pln.loc[: C.SAMPLE_END],
    }
    _validate(out)
    return out


def _validate(d: dict[str, pd.DataFrame]) -> None:
    """Fail loudly on data problems instead of silently propagating them."""
    r = d["returns"]
    if r.isna().any().any():
        bad = r[r.isna().any(axis=1)]
        raise ValueError(f"Missing monthly returns after cleaning:\n{bad}")
    if d["cash"].isna().any():
        raise ValueError("Missing cash returns")
    if (r.abs() > 0.5).any().any():
        raise ValueError("Implausible monthly return (>50%) - check the raw data")


def summary_table(d: dict[str, pd.DataFrame]) -> pd.DataFrame:
    r = pd.concat([d["returns"], d["cash"]], axis=1)
    ann = pd.DataFrame(
        {
            "Mean (ann., %)": r.mean() * 12 * 100,
            "Vol (ann., %)": r.std() * np.sqrt(12) * 100,
            "Min month (%)": r.min() * 100,
            "Max month (%)": r.max() * 100,
            "Skew": r.skew(),
            "Months": r.count(),
        }
    )
    ann.index = [C.ASSET_LABELS[c] for c in ann.index]
    return ann.round(2)
