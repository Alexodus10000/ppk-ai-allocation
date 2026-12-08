"""Central configuration: every tunable choice of the study lives here.

Changing a value here and re-running ``python run_all.py`` regenerates every
table and figure used in the manuscript.
"""
from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

SEED = 42

# --------------------------------------------------------------------------- data
DOWNLOAD_START = "2008-01-01"   # extra history for 12-month look-back features
SAMPLE_END = "2026-10-31"       # last month with all series available (FRED yields)

# Yahoo Finance tickers (USD-denominated ETFs are converted to PLN with USD/PLN)
YAHOO_TICKERS = {
    "EPOL": "EPOL",        # iShares MSCI Poland ETF  -> Polish equities
    "ACWI": "ACWI",        # iShares MSCI ACWI ETF     -> global equities
    "GLD": "GLD",          # SPDR Gold Shares          -> gold
    "USDPLN": "USDPLN=X",
    "EURPLN": "EURPLN=X",
    "VIX": "^VIX",
}

# FRED series (OECD MEI, monthly averages, percent per annum)
FRED_SERIES = {
    "PL10Y": "IRLTLT01PLM156N",   # Poland 10-year government bond yield
    "PL3M": "IR3TIB01PLM156N",    # Poland 3-month interbank rate (WIBOR 3M)
    "US10Y": "IRLTLT01USM156N",   # US 10-year government bond yield
}

# Synthetic Polish government bond total-return index from the 10Y yield
BOND_DURATION = 7.0     # modified duration of a broad PL government bond index
BOND_CONVEXITY = 60.0

# Investable universe (all returns in PLN). Cash = WIBOR 3M.
ASSETS = ["PL_EQ", "GL_EQ", "PL_BOND", "GOLD"]
ASSET_LABELS = {
    "PL_EQ": "Polish equities",
    "GL_EQ": "Global equities (PLN)",
    "PL_BOND": "Polish gov. bonds",
    "GOLD": "Gold (PLN)",
    "CASH": "Cash (WIBOR 3M)",
}
EQUITY_ASSETS = ["PL_EQ", "GL_EQ"]

# --------------------------------------------------------------------------- models
OOS_START = "2015-12-31"   # first decision date; first out-of-sample return is Jan 2016
REFIT_EVERY = 12           # months between re-estimations (expanding window)
CV_SPLITS = 4              # time-series CV folds used for hyper-parameter tuning
CV_GAP = 1                 # months purged between CV train and validation blocks
N_REGIMES = 3              # Gaussian-mixture market regimes

# --------------------------------------------------------------------------- portfolio
RISK_AVERSION = 5.0        # gamma in  max  w'mu - gamma/2 w'Sigma w
TURNOVER_PENALTY = 0.05    # tau in  - tau * ||w - w_prev||^2  (smooths trading; fixed ex ante)
COV_WINDOW = 60            # months of history for the Ledoit-Wolf covariance
MAX_ASSET_WEIGHT = 0.60
MAX_EQUITY_WEIGHT = 0.80   # upper bound of the equity share of long-dated PPK funds
MAX_GOLD_WEIGHT = 0.20
COST_BPS = 25              # one-way transaction cost per unit of turnover (basis points)
COST_GRID_BPS = [0, 10, 25, 50, 100]
RISK_AVERSION_GRID = [2.0, 5.0, 10.0]
# Risk-budget variant (added after the main results; reported as such): maximise the forecast
# return subject to an ex-ante volatility no higher than the PPK-style benchmark's.
RISK_BUDGET_BENCHMARK = "PPK 70/30"
RISK_BUDGET_FRACTIONS = [0.8, 1.0]   # app profiles: "Calmer" and "No more risk than PPK"
RISK_BUDGET_TAU_GRID = [0.0, 0.02, 0.05, 0.1, 0.2]   # turnover-penalty robustness of the variant

# --------------------------------------------------------------------------- saver illustration
MONTHLY_SAVING = 500.0     # zł paid in at the start of every month
BELKA_TAX = 0.19           # Polish tax on deposit interest and capital gains
HICP_URL = ("https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/prc_hicp_minr"
            "?geo=PL&coicop18=TOTAL&unit=I25&sinceTimePeriod=2010-01")   # Polish HICP, 2025 = 100
