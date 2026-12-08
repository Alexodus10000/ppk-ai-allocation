"""PPK AI Allocator - interactive dashboard.

Run after ``python run_all.py``:

    streamlit run app/streamlit_app.py

The app reads the out-of-sample forecasts and regimes produced by the pipeline
and re-runs the portfolio optimiser live for the risk aversion, trading cost
and forecasting model chosen in the sidebar.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ppk import config as C  # noqa: E402
from ppk import metrics, portfolio  # noqa: E402

APP = C.RESULTS / "app"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BENCH_COLOR = {"PPK 70/30": SERIES[1], "60/40": SERIES[4], "Equal weight (1/N)": SERIES[3],
               "Risk parity": SERIES[5], "Trend-filtered PPK": SERIES[6], "Cash (WIBOR)": "#9c9c9c"}
ASSET_COLOR = {"PL_EQ": SERIES[7], "GL_EQ": SERIES[0], "PL_BOND": SERIES[2], "GOLD": SERIES[3], "CASH": "#bdbdbd"}
REGIME_COLOR = {"Calm": "#84b9f3", "Rising rates": "#f2a600", "Stress": "#ec4647"}
MODELS = {"ENS": "AI-Ensemble (RF + GBM + MLP)", "MLP": "Neural network (MLP)", "GBM": "Gradient boosting",
          "RF": "Random forest", "RIDGE": "Ridge regression", "HIST": "Historical mean (no AI)"}

st.set_page_config(page_title="PPK AI Allocator", layout="wide")


@st.cache_data
def load():
    if not (APP / "forecasts.csv").exists():
        return None
    R = pd.read_csv(APP / "returns.csv", index_col=0, parse_dates=True)
    cash = pd.read_csv(APP / "cash.csv", index_col=0, parse_dates=True).iloc[:, 0]
    fc = pd.read_csv(APP / "forecasts.csv", index_col=[0, 1], parse_dates=[0])
    reg = pd.read_csv(APP / "regimes.csv", index_col=0, parse_dates=True)
    w = pd.read_csv(APP / "weights.csv", index_col=[0, 1], parse_dates=[1])
    return R, cash, fc, reg, w


@st.cache_data
def ai_weights(model: str, gamma: float, tau: float):
    R, cash, fc, _, _ = load()
    mu = fc[model].unstack("asset")[C.ASSETS]
    return portfolio.optimised_weights(mu, R.sub(cash, axis=0), gamma=gamma, tau=tau)


loaded = load()
if loaded is None:
    st.error("No results found. Run `python run_all.py` first.")
    st.stop()
R, cash, fc, reg, w_all = loaded

# ------------------------------------------------------------------ sidebar
st.sidebar.header("Settings")
model = st.sidebar.selectbox("Forecasting model", list(MODELS), format_func=MODELS.get)
gamma = st.sidebar.slider("Risk aversion (gamma)", 1.0, 15.0, float(C.RISK_AVERSION), 0.5,
                          help="Higher = more conservative portfolio")
tau = st.sidebar.slider("Turnover penalty (tau)", 0.0, 0.5, float(C.TURNOVER_PENALTY), 0.01)
cost = st.sidebar.slider("Transaction cost (bp per trade)", 0, 100, C.COST_BPS, 5)
benches = st.sidebar.multiselect("Benchmarks", list(BENCH_COLOR), default=["PPK 70/30", "Equal weight (1/N)"])
st.sidebar.caption("Out-of-sample period: Jan 2016 - Oct 2026. All returns in PLN, net of costs.")

w_ai = ai_weights(model, gamma, tau)
bt_ai = portfolio.backtest(w_ai, R, cash, cost)
bts = {"AI portfolio": bt_ai}
for b in benches:
    bts[b] = portfolio.backtest(w_all.loc[b], R, cash, cost)
ref = portfolio.backtest(w_all.loc["PPK 70/30"], R, cash, cost)

# ------------------------------------------------------------------ header
st.title("PPK AI Allocator")
st.markdown("Regime-aware, machine-learning asset allocation for Polish retirement savers, "
            "benchmarked against a PPK-style 70/30 fund. *Research prototype - not investment advice.*")

last = w_ai.index[-1]
cur_reg = reg.loc[last]
c1, c2, c3, c4 = st.columns(4)
p_ai, p_ref = metrics.performance(bt_ai), metrics.performance(ref)
c1.metric("Current regime", cur_reg.idxmax(), f"{cur_reg.max():.0%} probability", delta_color="off")
c2.metric("Sharpe ratio", f"{p_ai['Sharpe']:.2f}", f"{p_ai['Sharpe'] - p_ref['Sharpe']:+.2f} vs PPK")
c3.metric("Max drawdown", f"{p_ai['Max DD (%)']:.1f}%", f"{p_ai['Max DD (%)'] - p_ref['Max DD (%)']:+.1f} pp vs PPK")
c4.metric("Annual return (CAGR)", f"{p_ai['CAGR (%)']:.1f}%", f"{p_ai['CAGR (%)'] - p_ref['CAGR (%)']:+.1f} pp vs PPK")

# ------------------------------------------------------------------ recommendation
left, right = st.columns([1, 2])
with left:
    st.subheader(f"Allocation for {(last + pd.offsets.MonthEnd(1)):%b %Y}")
    cur = w_ai.loc[last].copy()
    cur["CASH"] = 1 - cur.sum()
    fig = go.Figure(go.Bar(
        x=cur.values * 100, y=[C.ASSET_LABELS[a] for a in cur.index], orientation="h",
        marker_color=[ASSET_COLOR[a] for a in cur.index],
        text=[f"{v:.0%}" for v in cur.values], textposition="outside",
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_layout(height=300, margin=dict(l=0, r=30, t=10, b=10), xaxis_title="Weight (%)",
                      yaxis=dict(autorange="reversed", automargin=True), xaxis=dict(range=[0, max(70, cur.max() * 115)]))
    st.plotly_chart(fig, use_container_width=True)
    mu_now = fc[model].xs(last, level="date")[C.ASSETS] * 1200
    st.caption("Model's expected excess return next month (annualised): " +
               ", ".join(f"{C.ASSET_LABELS[a]} {mu_now[a]:+.1f}%" for a in C.ASSETS))

with right:
    st.subheader("Growth of PLN 10,000")
    fig = go.Figure()
    for k, bt in bts.items():
        wealth = (1 + bt["net"]).cumprod() * 10_000
        fig.add_trace(go.Scatter(x=wealth.index, y=wealth.values, name=k, mode="lines",
                                 line=dict(width=3 if k == "AI portfolio" else 2,
                                           color=SERIES[0] if k == "AI portfolio" else BENCH_COLOR[k]),
                                 hovertemplate="%{x|%b %Y}: PLN %{y:,.0f}<extra>" + k + "</extra>"))
    fig.update_layout(height=340, hovermode="x unified", margin=dict(l=0, r=0, t=10, b=0),
                      yaxis_title="PLN", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ tabs
t1, t2, t3, t4 = st.tabs(["Performance table", "Drawdowns", "Allocation history", "Market regimes"])
with t1:
    tab = metrics.performance_table(bts)
    st.dataframe(tab.style.format("{:.2f}"), use_container_width=True)
with t2:
    fig = go.Figure()
    for k, bt in bts.items():
        dd = metrics.drawdown_series(bt["net"]) * 100
        fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name=k, mode="lines",
                                 line=dict(color=SERIES[0] if k == "AI portfolio" else BENCH_COLOR[k])))
    fig.update_layout(height=360, hovermode="x unified", yaxis_title="Drawdown (%)")
    st.plotly_chart(fig, use_container_width=True)
with t3:
    w = w_ai.copy()
    w["CASH"] = 1 - w.sum(axis=1)
    fig = go.Figure()
    for a in ["PL_EQ", "GL_EQ", "PL_BOND", "GOLD", "CASH"]:
        fig.add_trace(go.Scatter(x=w.index, y=w[a] * 100, name=C.ASSET_LABELS[a], stackgroup="one",
                                 line=dict(width=0.5, color="white"), fillcolor=ASSET_COLOR[a],
                                 hovertemplate="%{x|%b %Y}: %{y:.0f}%<extra>" + C.ASSET_LABELS[a] + "</extra>"))
    fig.update_layout(height=360, yaxis=dict(range=[0, 100], title="Weight (%)"), hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
with t4:
    fig = go.Figure()
    for r in reg.columns:
        fig.add_trace(go.Scatter(x=reg.index, y=reg[r] * 100, name=r, stackgroup="one",
                                 line=dict(width=0.5, color="white"), fillcolor=REGIME_COLOR.get(r)))
    fig.update_layout(height=360, yaxis=dict(range=[0, 100], title="Probability (%)"), hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Gaussian-mixture regimes on VIX, Polish equity volatility, USD/PLN, yield changes and the "
               "term spread; re-estimated every year using only past data.")
