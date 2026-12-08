"""External validation: the frozen Polish pipeline applied to savers in two other markets.

Specified on 2026-12-09, before any of its results were computed: this file and its data snapshot
were committed to the repository before the first run (see the git history). Nothing is re-tuned.
The features, models, hyper-parameter grids, gamma, tau, the risk cap, the constraints, the costs and
the out-of-sample period are exactly those of the Polish study; only the data change.

Each market is a saver in that country investing in home currency (EUR):

    home equities     iShares MSCI country ETF converted at EUR/USD   (internal code PL_EQ)
    global equities   ACWI converted at EUR/USD                        (GL_EQ)
    home bonds        synthetic 10-year government bond index          (PL_BOND)
    gold              GLD converted at EUR/USD                         (GOLD)
    cash              home 3-month interbank rate                      (CASH)

The internal codes of the Polish study are reused so that the frozen code runs unchanged. The
market-state variables map the same way: USDPLN -> EUR per USD, EURPLN -> EUR/CHF (a second
exchange rate that moves in stress), PL10Y -> home 10-year yield, PL3M -> home 3-month rate.
The benchmark is the same home-biased 70/30 fund as PPK (40% home equities, 30% global
equities, 30% home bonds). Germany is a large, stable market; Italy, like Poland, combines a
volatile home stock market with risky government bonds.

Pre-specified hypotheses, reported whatever the outcome (one-sided bootstrap tests):
    H1  the risk-capped AI-Ensemble has a higher net Sharpe ratio than the home-biased 70/30 fund;
    H2  it has a higher net Sharpe ratio than the equal-weight (1/N) portfolio;
    H3  it has a smaller maximum drawdown than the home-biased 70/30 fund (reported, not tested).
Also reported: the pre-specified cautious AI-Ensemble (gamma = 5) against the 70/30 fund, the
same optimiser fed with historical means, and the pooled out-of-sample R^2 of the forecasts.
"""
from __future__ import annotations

import pandas as pd

from . import config as C
from . import data, features, metrics, models, portfolio

MARKETS = {
    "Germany": {"code": "DE", "equity": "EWG", "y10": "IRLTLT01DEM156N", "y3m": "IR3TIB01DEM156N"},
    "Italy": {"code": "IT", "equity": "EWI", "y10": "IRLTLT01ITM156N", "y3m": "IR3TIB01ITM156N"},
}
FX_TICKERS = {"EURUSD": "EURUSD=X", "EURCHF": "EURCHF=X"}
EXT_DIR = C.DATA_RAW / "external"

AI_MAIN, AI_CAP, HIST_CAP = "AI-Ensemble", "AI-Ensemble (risk-capped)", "MV-Historical (risk-capped)"
HOME, EW = "Home-biased 70/30", "Equal weight (1/N)"
STRATEGIES = [AI_MAIN, AI_CAP, HIST_CAP, HOME, EW]
TESTS = [(AI_CAP, HOME), (AI_CAP, EW), (AI_CAP, HIST_CAP), (AI_MAIN, HOME)]


def _download(market: str, refresh: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily closes (home ETF, EUR/USD, EUR/CHF) and monthly FRED yields, cached in data/raw/external."""
    m = MARKETS[market]
    ypath, fpath = EXT_DIR / f"{m['code']}_yahoo_daily.csv", EXT_DIR / f"{m['code']}_fred.csv"
    if ypath.exists() and fpath.exists() and not refresh:
        return (pd.read_csv(ypath, index_col=0, parse_dates=True),
                pd.read_csv(fpath, index_col=0, parse_dates=True))
    import pandas_datareader.data as web
    import yfinance as yf

    frames = {}
    for name, ticker in {"EQUITY": m["equity"], **FX_TICKERS}.items():
        close = yf.download(ticker, start=C.DOWNLOAD_START, progress=False, auto_adjust=True)["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        frames[name] = close.rename(name)
    daily = pd.concat(frames.values(), axis=1).sort_index()
    daily.index.name = "date"
    fred = web.DataReader([m["y10"], m["y3m"]], "fred", C.DOWNLOAD_START)
    fred.columns = ["Y10", "Y3M"]
    fred.index.name = "date"
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(ypath)
    fred.to_csv(fpath)
    return daily, fred


def build_monthly(market: str, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """The monthly dataset of ``market`` in the layout of ``data.build_monthly`` (EUR instead of PLN)."""
    ext_daily, ext_fred = _download(market, refresh)
    base_daily = data._download_yahoo(False)   # ACWI, GLD and VIX from the Polish snapshot
    base_fred = data._download_fred(False)     # US 10-year yield from the Polish snapshot
    daily = pd.DataFrame({
        "EPOL": ext_daily["EQUITY"],
        "ACWI": base_daily["ACWI"],
        "GLD": base_daily["GLD"],
        "USDPLN": 1.0 / ext_daily["EURUSD"],   # euro per US dollar
        "EURPLN": ext_daily["EURCHF"],
        "VIX": base_daily["VIX"],
    })
    fred = pd.DataFrame({"PL10Y": ext_fred["Y10"], "PL3M": ext_fred["Y3M"], "US10Y": base_fred["US10Y"]})
    return data.assemble(daily, fred)


def run_market(market: str) -> dict[str, pd.DataFrame]:
    """Run the frozen walk-forward study for one market and return its performance and tests."""
    d = build_monthly(market)
    R, cash = d["returns"], d["cash"]
    excess = R.sub(cash, axis=0)
    panel, state = features.build_panel(d)
    wf = models.walk_forward(panel, state, verbose=False)
    fc = wf["forecasts"]
    mu = {m: fc[m].unstack("asset")[C.ASSETS] for m in ["ENS", "HIST"]}
    w = {AI_MAIN: portfolio.optimised_weights(mu["ENS"], excess),
         AI_CAP: portfolio.risk_budget_weights(mu["ENS"], excess),
         HIST_CAP: portfolio.risk_budget_weights(mu["HIST"], excess)}
    bench = portfolio.benchmark_weights(w[AI_MAIN].index, R, cash)
    w[HOME], w[EW] = bench["PPK 70/30"], bench["Equal weight (1/N)"]
    bts = {k: portfolio.backtest(v, R, cash) for k, v in w.items()}
    perf = metrics.performance_table(bts).loc[STRATEGIES, ["CAGR (%)", "Vol (%)", "Sharpe", "Max DD (%)"]]
    tests = pd.DataFrame({f"{a} vs {b}": metrics.sharpe_diff_test(bts[a], bts[b]) for a, b in TESTS}).T
    fm = models.forecast_metrics(fc, wf["targets"])
    r2 = fm[(fm["Scope"] == "All assets") & (fm["Model"] == "ENS")]["R2_oos (%)"].iloc[0]
    return {"performance": perf, "tests": tests, "r2": r2}


def run_all_markets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Performance (market x strategy) and Sharpe tests (market x comparison) for every market."""
    perf, tests = {}, {}
    for market in MARKETS:
        res = run_market(market)
        perf[market] = res["performance"]
        t = res["tests"].copy()
        t.loc["Pooled out-of-sample R2 of AI-Ensemble (%)"] = [res["r2"], None, None, None]
        tests[market] = t
    return pd.concat(perf, names=["Market", "Strategy"]), pd.concat(tests, names=["Market", "Test"])
