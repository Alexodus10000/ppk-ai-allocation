"""PPK AI Allocator - a plain-language dashboard for individual Polish investors (IKE/IKZE).

Run after ``python run_all.py``:

    streamlit run app/streamlit_app.py

The app reads the out-of-sample forecasts and market regimes produced by the
pipeline and re-runs the portfolio optimiser live. By default the AI portfolio
takes no more risk than a PPK-style fund (an ex-ante volatility cap) and
maximises the forecast return within it; the expert settings allow the
research paper's mean-variance setting, another model, the turnover penalty and
the trading cost. Finance terms appear only in brackets.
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
AI_COLOR, PPK_COLOR, PAID_COLOR, BANK_COLOR = "#257de0", "#f47230", "#9c9c9c", "#00b894"
BELKA_TAX = 0.19  # Polish tax on interest and capital gains
IKE_LIMIT, IKZE_LIMIT, IKZE_LIMIT_SELF = 28_260, 11_304, 16_956  # 2026 yearly contribution limits (zł)
LONG_HORIZON = 15  # years to retirement below which the calmer profile is recommended
EW_COLOR = "#8e6cc9"
PIT_RATES = {"12%": 0.12, "32%": 0.32, "19% (self-employed, flat tax)": 0.19}
ASSET_NAME = {
    "PL_EQ": "Polish companies (stocks)",
    "GL_EQ": "Global companies (stocks)",
    "PL_BOND": "Polish government bonds",
    "GOLD": "Gold",
    "CASH": "Cash (savings rate)",
}
ASSET_COLOR = {"PL_EQ": "#ec4647", "GL_EQ": "#257de0", "PL_BOND": "#00b894", "GOLD": "#f2a600", "CASH": "#bdbdbd"}
MOOD = {
    "Calm": ("Calm markets", "Prices are moving normally and fear is low.", "#84b9f3"),
    "Rising rates": ("Interest rates rising", "Bond yields are climbing, which usually hurts bonds.", "#f2a600"),
    "Stress": ("Market stress", "Fear is high and prices are swinging a lot.", "#ec4647"),
}
PROFILES = {  # plain-language risk profiles -> share of the PPK-style fund's risk the AI may take
    "No more risk than PPK": (1.0, "The AI aims for the most growth but may never take more risk than a PPK-style "
                                   "fund. The limit is a ceiling, not a target: it was reached in only 1 month in 20."),
    "Calmer": (0.8, "About a fifth less risk than a PPK-style fund, for a smoother ride."),
}
MODELS = {"ENS": "AI team of models (ensemble)", "MLP": "Neural network", "GBM": "Gradient boosting",
          "RF": "Random forest", "RIDGE": "Ridge regression", "AR": "Classical time-series model (AR(1))",
          "HIST": "No AI (historical averages)"}

st.set_page_config(page_title="PPK AI Allocator", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1200px; padding-top: 2rem;}
.card {border-radius: 14px; padding: 20px 22px; background: rgba(127,127,127,0.08); height: 100%;}
.card h4 {margin: 0 0 6px 0; font-size: 1.05rem;}
.card .big {font-size: clamp(1.4rem, 2.4vw, 2rem); white-space: nowrap; font-weight: 700; line-height: 1.15; margin: 4px 0 6px 0;}
.card .vs {font-size: 0.95rem; opacity: 0.8;}
.card .term {font-size: 0.85rem; opacity: 0.65;}
.good {color: #0a8f3c;} .bad {color: #c0392b;}
.mood {border-radius: 14px; padding: 16px 20px; color: #14213D;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------- data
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


@st.cache_data(show_spinner="The AI is building your portfolio…")
def ai_weights(model: str, mode: str, param: float, tau: float) -> pd.DataFrame:
    """mode 'budget': highest forecast return at ``param`` x the PPK fund's risk (ex ante);
    mode 'gamma': the research paper's mean-variance optimiser with risk aversion ``param``."""
    R, cash, fc, _, _ = load()
    mu = fc[model].unstack("asset")[C.ASSETS]
    excess = R.sub(cash, axis=0)
    if mode == "budget":
        return portfolio.risk_budget_weights(mu, excess, vol_fraction=param, tau=tau)
    return portfolio.optimised_weights(mu, excess, gamma=param, tau=tau)


def simulate_savings(monthly_returns: pd.Series, monthly: float, start: float) -> pd.DataFrame:
    """Deposit ``monthly`` at the start of every month, then earn that month's return."""
    bal, paid, rows = start, start, []
    for d, r in monthly_returns.items():
        bal = (bal + monthly) * (1 + r)
        paid += monthly
        rows.append((d, bal, paid))
    return pd.DataFrame(rows, columns=["date", "balance", "paid"]).set_index("date")


def worst_setback(sim: pd.DataFrame) -> float:
    """Largest fall of the investment gain (balance minus money paid in) below its previous high, in zł."""
    gain = sim["balance"] - sim["paid"]
    return float((gain - gain.cummax()).min())


def months_to_recover(monthly_returns: pd.Series) -> int:
    """Months from the start of the deepest fall until the value regains its previous high (to the end if never)."""
    wealth = (1 + monthly_returns).cumprod()
    peak = wealth.cummax()
    dd = wealth / peak - 1
    trough = dd.idxmin()
    start = wealth.loc[:trough].idxmax()
    after = wealth.loc[trough:]
    back = after[after >= peak.loc[trough]]
    end = back.index[0] if len(back) else wealth.index[-1]
    return int(((wealth.index > start) & (wealth.index <= end)).sum())


def zl(x: float) -> str:
    return f"{x:,.0f} zł".replace(",", " ")


loaded = load()
if loaded is None:
    st.error("No results found. Run `python run_all.py` first.")
    st.stop()
R, cash, fc, reg, w_all = loaded


@st.cache_data
def load_hicp():
    f = APP / "hicp.csv"
    return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0] if f.exists() else None


hicp = load_hicp()

# ---------------------------------------------------------------------- expert settings (sidebar)
with st.sidebar:
    st.header("Expert settings")
    st.caption("You can ignore these. The defaults are the recommended setting.")
    model = st.selectbox("Forecasting method", list(MODELS), format_func=MODELS.get)
    manual = st.checkbox("Use the paper's original setting (mean-variance, risk aversion γ)")
    gamma_manual = st.slider("Risk aversion (γ)", 1.0, 15.0, float(C.RISK_AVERSION), 0.5, disabled=not manual)
    tau = st.slider("Trading brake (turnover penalty τ)", 0.0, 0.5, float(C.TURNOVER_PENALTY), 0.01)
    cost = st.slider("Trading cost per trade (basis points)", 0, 100, C.COST_BPS, 5)

# ---------------------------------------------------------------------- header
st.title("📈 PPK AI Allocator")
st.markdown(
    "**Move your savings from a bank deposit into investing, without taking more risk than PPK.** "
    "Half of Polish household savings sit in bank deposits, and seven in ten Poles don't invest at all, although "
    "many would like to start. Meanwhile prices have risen faster than deposit interest. The one investment many "
    "people already have, PPK, puts much of its money in "
    "Polish stocks, which have been volatile. This tool builds a ready monthly plan for your own IKE or IKZE "
    "retirement account: a spread of investments whose risk the AI keeps at or below a PPK-style fund's, with "
    "everything shown in złoty, against a bank deposit, a PPK-style fund and a simple no-AI split."
)
st.warning("**Keep your PPK.** Your employer adds 1.5% of your salary and the state adds a 250 zł welcome payment "
           "and 240 zł a year: money you give up if you opt out. This tool is for your savings *beyond* PPK. It "
           "compares investment mixes, not accounts, so the PPK-style fund below is a yardstick, not a rival.",
           icon="🛡️")

# ---------------------------------------------------------------------- user choices
c0, c1, c2, c3 = st.columns([0.9, 1.3, 1, 1])
with c0:
    years_left = st.number_input("**1. Years until you retire**", 0, 50, 30, 1)
far = years_left >= LONG_HORIZON
with c1:
    # Like a target-date PPK fund, savers close to retirement are steered to the calmer setting.
    profile = st.radio("**2. How much risk do you want to take?**", list(PROFILES), index=0 if far else 1,
                       horizontal=True, key=f"profile_{far}",
                       format_func=lambda k: k + (" (recommended)" if (k == "Calmer") != far else ""))
    st.caption(PROFILES[profile][1] + ("" if far else
               f" Recommended because you retire in under {LONG_HORIZON} years: there is less time to recover from a fall."))
with c2:
    monthly = st.number_input("**3. How much do you save each month? (zł)**", 0, 100_000, 500, 100)
with c3:
    start_amt = st.number_input("**4. Savings you move in now (zł)**", 0, 10_000_000, 0, 1000)

mode, param = ("gamma", gamma_manual) if manual else ("budget", PROFILES[profile][0])
w_ai = ai_weights(model, mode, param, tau)
bt_ai = portfolio.backtest(w_ai, R, cash, cost)
bt_ppk = portfolio.backtest(w_all.loc["PPK 70/30"], R, cash, cost)
p_ai, p_ppk = metrics.performance(bt_ai), metrics.performance(bt_ppk)
sim_ai = simulate_savings(bt_ai["net"], monthly, start_amt)
sim_ppk = simulate_savings(bt_ppk["net"], monthly, start_amt)
bt_ew = portfolio.backtest(w_all.loc["Equal weight (1/N)"], R, cash, cost)  # the simple no-AI alternative
sim_ew = simulate_savings(bt_ew["net"], monthly, start_amt)
p_ew = metrics.performance(bt_ew)
# What most Poles do instead: a bank deposit at the WIBOR rate (generous: deposits usually pay less), after tax
sim_bank = simulate_savings(cash.reindex(bt_ai.index).fillna(0) * (1 - BELKA_TAX), monthly, start_amt)
start_label, end_label = f"{bt_ai.index[0]:%B %Y}", f"{bt_ai.index[-1]:%B %Y}"

st.divider()

# ---------------------------------------------------------------------- what this means for you
st.subheader("What this means for you")
st.caption(f"AI portfolio vs a typical PPK-style fund (70% stocks, 30% bonds), {start_label} – {end_label}, after trading costs.")


def card(col, title, big, vs, term, good: bool):
    cls = "good" if good else "bad"
    col.markdown(f"<div class='card'><h4>{title}</h4><div class='big {cls}'>{big}</div>"
                 f"<div class='vs'>{vs}</div><div class='term'>{term}</div></div>", unsafe_allow_html=True)


k4, k1, k2, k3 = st.columns(4)
dd_ai, dd_ppk = p_ai["Max DD (%)"], p_ppk["Max DD (%)"]
card(k1, "Smaller falls in bad times", f"−{abs(dd_ai):.0f}%",
     f"Worst drop from a high point. PPK-style fund: −{abs(dd_ppk):.0f}%", "(maximum drawdown)", dd_ai > dd_ppk)
vol_cut = 1 - p_ai["Vol (%)"] / p_ppk["Vol (%)"]
card(k2, "A smoother ride", f"{abs(vol_cut):.0%}",
     f"{'Less' if vol_cut > 0 else 'More'} up-and-down than the PPK-style fund "
     f"(typical yearly swing {p_ai['Vol (%)']:.1f}% vs {p_ppk['Vol (%)']:.1f}%)", "(volatility)", vol_cut > 0)
card(k3, "Growth per unit of risk", f"{p_ai['Sharpe']:.2f}",
     f"PPK-style fund: {p_ppk['Sharpe']:.2f}. Higher is better.", "(Sharpe ratio)", p_ai["Sharpe"] > p_ppk["Sharpe"])
card(k4, "More growth each year" if p_ai["CAGR (%)"] >= p_ppk["CAGR (%)"] else "Growth each year", f"{p_ai['CAGR (%)']:.1f}%",
     f"a year, vs {p_ppk['CAGR (%)']:.1f}% for the PPK-style fund", "(annual return, CAGR)", p_ai["CAGR (%)"] >= p_ppk["CAGR (%)"])

# Plain-language verdict
gain_diff = sim_ai["balance"].iloc[-1] - sim_ppk["balance"].iloc[-1]
if p_ai["CAGR (%)"] >= p_ppk["CAGR (%)"]:
    verdict = (f"**The upside:** without taking more risk than a PPK-style fund, the AI mix **grew faster** "
               f"({p_ai['CAGR (%)']:.1f}% vs {p_ppk['CAGR (%)']:.1f}% a year) **and fell less** in bad times "
               f"(−{abs(p_ai['Max DD (%)']):.0f}% vs −{abs(p_ppk['Max DD (%)']):.0f}% at the worst point).")
else:
    verdict = (f"**The trade-off:** this calmer mix fell much less in bad times, but grew a little slower "
               f"({p_ai['CAGR (%)']:.1f}% vs {p_ppk['CAGR (%)']:.1f}% a year). For more growth, choose "
               "**No more risk than PPK**.")
st.info(verdict)

st.divider()

# ---------------------------------------------------------------------- monthly savings simulator
st.subheader("💰 Monthly savings simulator")
paid = sim_ai["paid"].iloc[-1]
bank_diff = sim_ai["balance"].iloc[-1] - sim_bank["balance"].iloc[-1]
s1, s2, s3, s4 = st.columns(4)
s1.metric("You would have paid in", zl(paid))
s2.metric("With the AI portfolio", zl(sim_ai["balance"].iloc[-1]),
          f"{zl(gain_diff)} vs PPK-style" if gain_diff < 0 else f"+{zl(gain_diff)} vs PPK-style")
s3.metric("With a PPK-style fund", zl(sim_ppk["balance"].iloc[-1]))
s4.metric("In a bank deposit", zl(sim_bank["balance"].iloc[-1]))

fig = go.Figure()
fig.add_trace(go.Scatter(x=sim_ai.index, y=sim_ai["paid"], name="Money you paid in", mode="lines",
                         line=dict(color=PAID_COLOR, width=2, dash="dash"),
                         hovertemplate="%{x|%b %Y}: %{y:,.0f} zł<extra>Paid in</extra>"))
fig.add_trace(go.Scatter(x=sim_bank.index, y=sim_bank["balance"], name="Bank deposit", mode="lines",
                         line=dict(color=BANK_COLOR, width=2.5),
                         hovertemplate="%{x|%b %Y}: %{y:,.0f} zł<extra>Bank deposit</extra>"))
fig.add_trace(go.Scatter(x=sim_ppk.index, y=sim_ppk["balance"], name="PPK-style fund", mode="lines",
                         line=dict(color=PPK_COLOR, width=2.5),
                         hovertemplate="%{x|%b %Y}: %{y:,.0f} zł<extra>PPK-style fund</extra>"))
fig.add_trace(go.Scatter(x=sim_ew.index, y=sim_ew["balance"], name="Simple equal split (no AI)", mode="lines",
                         line=dict(color=EW_COLOR, width=2, dash="dot"),
                         hovertemplate="%{x|%b %Y}: %{y:,.0f} zł<extra>Simple equal split</extra>"))
fig.add_trace(go.Scatter(x=sim_ai.index, y=sim_ai["balance"], name="AI portfolio", mode="lines",
                         line=dict(color=AI_COLOR, width=3.5),
                         hovertemplate="%{x|%b %Y}: %{y:,.0f} zł<extra>AI portfolio</extra>"))
fig.update_layout(height=380, hovermode="x unified", margin=dict(l=0, r=0, t=10, b=0),
                  yaxis_title="Your savings (zł)", legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, width="stretch")

ws_ai, ws_ppk = worst_setback(sim_ai), worst_setback(sim_ppk)
rec_ai, rec_ppk = months_to_recover(bt_ai["net"]), months_to_recover(bt_ppk["net"])
st.markdown(
    f"Saving **{zl(monthly)} a month** from {start_label}: at the worst moment your gains would have been "
    f"**{zl(abs(ws_ai))} below their previous high** with the AI portfolio, versus **{zl(abs(ws_ppk))}** "
    f"with the PPK-style fund. After its worst fall the AI portfolio took **{rec_ai} months** to get back to its "
    f"previous high, against **{rec_ppk} months** for the PPK-style fund. Falls like these are normal; the investors "
    "who lose most are those who sell during them. Smaller setbacks make it easier to keep saving through a crisis."
)
# In today's money: every payment re-expressed at the latest price level (Eurostat HICP for Poland)
if hicp is not None and (monthly > 0 or start_amt > 0):
    dates = sim_ai.index
    paid_real = metrics.paid_in_today_money(dates, monthly, hicp) if monthly > 0 else 0.0
    p_hist = hicp.reindex(dates.union(dates - pd.offsets.MonthEnd(1))).ffill()
    price_rise = p_hist.loc[dates[-1]] / p_hist.loc[dates[0] - pd.offsets.MonthEnd(1)]
    paid_real += start_amt * price_rise
    real = {k: s["balance"].iloc[-1] - paid_real for k, s in
            [("bank", sim_bank), ("ppk", sim_ppk), ("ew", sim_ew), ("ai", sim_ai)]}
    sign = lambda x: f"+{zl(x)}" if x >= 0 else f"−{zl(abs(x))}"
    msg = (f"**In today's money.** Prices in Poland rose **{price_rise - 1:.0%}** since {start_label}, so the "
           f"{zl(paid)} you paid in is worth **{zl(paid_real)}** at today's prices. Against that, the bank deposit "
           f"{'lost' if real['bank'] < 0 else 'gained'} **{zl(abs(real['bank']))}** of buying power, while the real "
           f"gain was {sign(real['ppk'])} for the PPK-style fund, {sign(real['ew'])} for the simple equal split and "
           f"**{sign(real['ai'])}** for the AI portfolio. Leaving the deposit is the biggest decision you make here.")
    (st.error if real["bank"] < 0 else st.success)(msg, icon="🏷️")
elif bank_diff > 0:
    st.success(f"**Why start investing?** Over the same years, the same {zl(monthly)} a month would have ended "
               f"**{zl(bank_diff)} higher** in the AI portfolio than in a deposit.")
ew_end, ppk_end, ai_end = sim_ew["balance"].iloc[-1], sim_ppk["balance"].iloc[-1], sim_ai["balance"].iloc[-1]
st.markdown(
    f"**Where the advantage comes from.** Most of it needs no AI. Spreading money beyond Polish stocks is what cut "
    f"the falls: a simple equal split across the four investments had a worst drop of "
    f"−{abs(p_ew['Max DD (%)']):.0f}%, against −{abs(dd_ppk):.0f}% for the PPK-style fund, and reached "
    f"{zl(ew_end)} ({'+' if ew_end >= ppk_end else '−'}{zl(abs(ew_end - ppk_end))} vs the PPK-style fund). "
    f"The AI steered the mix within its risk limit and ended {'+' if ai_end >= ew_end else '−'}"
    f"{zl(abs(ai_end - ew_end))} vs the equal split. That extra is not proven: it depends on the trading-brake "
    "setting, and in a test on German and Italian savers the AI forecasts did worse than simple historical averages.")
st.caption("Bank deposit: earns the interbank rate (WIBOR 3M) minus the 19% tax on interest. Real deposits usually "
           "pay less than WIBOR, so this line flatters the bank. Simple equal split: 25% each in Polish stocks, "
           "global stocks, Polish bonds and gold, rebalanced monthly. Prices: Eurostat consumer price index (HICP) "
           "for Poland. Values in the chart are in złoty of each month, not adjusted for prices.")

st.divider()

# ---------------------------------------------------------------------- tax benefit of IKE / IKZE
st.subheader("🧾 The tax bonus of investing through IKE or IKZE")
pit_label = st.radio("Your income tax rate (PIT)", list(PIT_RATES), horizontal=True)
pit = PIT_RATES[pit_label]
yearly = 12 * monthly
gain_ai = max(sim_ai["balance"].iloc[-1] - paid, 0.0)
ikze_cap = IKZE_LIMIT_SELF if pit_label.startswith("19%") else IKZE_LIMIT
ikze_in = min(yearly, ikze_cap)
t1, t2 = st.columns(2)
card(t1, "IKE: no tax on your gains", zl(BELKA_TAX * gain_ai),
     f"tax you would not pay on the {zl(gain_ai)} the AI portfolio earned, if you keep the money until age 60",
     "(exemption from the 19% capital-gains 'Belka' tax)", True)
card(t2, "IKZE: tax back every year", zl(pit * ikze_in),
     f"a year from the tax office for paying in {zl(ikze_in)} at your {pit_label.split(' ')[0]} tax rate; "
     "withdrawals after 65 are taxed at a flat 10%", "(IKZE deduction from taxable income)", True)
st.write("")
notes = [f"2026 limits: IKE up to {zl(IKE_LIMIT)} a year, IKZE up to {zl(IKZE_LIMIT)} "
         f"({zl(IKZE_LIMIT_SELF)} if self-employed). You can have both."]
if yearly > IKE_LIMIT:
    notes.append(f"You plan {zl(yearly)} a year, more than the IKE limit, so only part of it would be tax-free.")
notes.append("Simplified: an ordinary brokerage account would often pay more tax than shown, because selling to "
             "rebalance each month realises gains. Tax rules can change; this is not tax advice.")
st.caption(" ".join(notes))

st.divider()

# ---------------------------------------------------------------------- this month's suggestion
last = w_ai.index[-1]
next_month = last + pd.offsets.MonthEnd(1)
left, right = st.columns([1.5, 1])
with left:
    st.subheader(f"🧺 Suggested mix for {next_month:%B %Y}")
    cur = w_ai.loc[last].copy()
    cur["CASH"] = max(0.0, 1 - cur.sum())
    cur = cur[cur > 0.005].sort_values(ascending=True)
    fig = go.Figure(go.Bar(
        x=cur.values * 100, y=[ASSET_NAME[a] for a in cur.index], orientation="h",
        marker_color=[ASSET_COLOR[a] for a in cur.index],
        text=[f"{v:.0%}  ·  {zl(v * monthly)}" for v in cur.values], textposition="outside",
        hovertemplate="%{y}: %{x:.0f}%<extra></extra>"))
    fig.update_layout(height=280, margin=dict(l=0, r=10, t=10, b=0), xaxis=dict(visible=False,
                      range=[0, max(75, cur.max() * 140)]), yaxis=dict(automargin=True))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Amounts show how this month's {zl(monthly)} would be split. "
               "The mix is re-checked every month.")
with right:
    st.subheader("🌤️ Market mood right now")
    mood_now = reg.loc[last]
    name, desc, color = MOOD.get(mood_now.idxmax(), (mood_now.idxmax(), "", "#dddddd"))
    st.markdown(f"<div class='mood' style='background:{color}'><b style='font-size:1.3rem'>{name}</b><br>"
                f"{desc}<br><span style='opacity:.75'>{mood_now.max():.0%} confidence "
                f"(market regime, Gaussian mixture model)</span></div>", unsafe_allow_html=True)
    st.write("")
    st.caption("The AI reads signals such as the market 'fear index' (VIX), the złoty exchange rate and "
               "interest rates, and adjusts the mix when the mood changes.")

st.divider()

# ---------------------------------------------------------------------- how it works + honesty
st.subheader("🚀 How to start")
h1, h2, h3 = st.columns(3)
h1.markdown("**1. Open an IKE or IKZE account** at a brokerage (most Polish brokers offer them online). "
            "IKZE gives tax back every year; IKE makes gains tax-free. You can have both.")
h2.markdown("**2. Set up a monthly transfer** of the amount you chose, and split it as in the suggested mix "
            "above: low-cost index funds (ETFs) for stocks and gold, and a Polish government bond fund for the "
            "bond part (no ETF tracks the exact bond index used here).")
h3.markdown("**3. Come back once a month** to see the updated mix, and keep saving through bad months: "
            "selling in a fall is what turns a temporary loss into a real one.")
st.write("")

with st.expander("ℹ️ How does it work? (30-second version)"):
    st.markdown("""
1. **It looks at the market every month.** Prices, the złoty, interest rates and the market 'fear index'.
2. **It recognises the market mood** (calm, rising interest rates, or stress), using an AI method that groups
   similar months together (unsupervised learning, Gaussian mixture model).
3. **Several AI models estimate next month's returns** (random forest, gradient boosting, a neural network),
   learning only from the past and retrained every year.
4. **It builds the mix with the most expected growth that is never riskier than a PPK-style fund**, measured
   with data available at the time (return maximisation under a volatility budget, with a turnover penalty to
   avoid unnecessary trading). Limits: at most 80% in stocks, 60% in any one investment and 20% in gold.
""")
with st.expander("⚖️ Honest limits"):
    st.markdown("""
- With risk capped at PPK's, the AI mix beat the PPK-style fund with **borderline statistical significance**
  (one-sided bootstrap test, p = 0.049). This setting was added after the original study, which is why it was
  re-tested on German and Italian savers (see below). The AI's return forecasts themselves are weak.
- Most of the benefit comes from **investing at all** and **spreading money beyond Polish stocks**
  (diversification). A simple equal split did nearly as well (growth per unit of risk 0.86 vs 0.94), and the AI
  beat it only with a moderate trading brake (τ between 0.02 and 0.05), not with none or a stronger one.
- **Tested elsewhere:** in a test fixed in advance for German and Italian savers, the same risk-capped design beat
  a home-biased fund in both countries, but simple historical averages did better than the AI forecasts. The
  spread of investments and the risk ceiling are what carry over; treat the AI steering as an optional extra.
- **Keep your PPK**: employer and state contributions are free money this tool does not replace.
- The results use US-listed index funds as stand-ins; in an IKE/IKZE you would buy European (UCITS) equivalents,
  whose returns differ slightly. The Polish bond series is a model-based index that no ETF tracks; a Polish
  government bond fund, or inflation-linked EDO savings bonds, is the practical substitute.
- **Past results do not guarantee future results.** This is a university research prototype, **not investment advice**.
""")

# ---------------------------------------------------------------------- expert view
with st.expander("📊 Expert view: full statistics and history"):
    t1, t2, t3 = st.tabs(["Performance table", "Mix over time", "Market mood over time"])
    with t1:
        bts = {"AI portfolio": bt_ai, "PPK 70/30": bt_ppk}
        for b in ["MV-Historical (PPK risk)", "AR(1) (PPK risk)", "60/40", "Equal weight (1/N)", "Risk parity",
                  "Vol-managed PPK (EWMA)", "Cash (WIBOR)"]:
            bts[b] = portfolio.backtest(w_all.loc[b], R, cash, cost)
        st.dataframe(metrics.performance_table(bts).style.format("{:.2f}"), width="stretch")
    with t2:
        w = w_ai.copy()
        w["CASH"] = (1 - w.sum(axis=1)).clip(lower=0)
        w.index = w.index + pd.offsets.MonthEnd(1)
        fig = go.Figure()
        for a in ["PL_EQ", "GL_EQ", "PL_BOND", "GOLD", "CASH"]:
            fig.add_trace(go.Scatter(x=w.index, y=w[a] * 100, name=ASSET_NAME[a], stackgroup="one",
                                     line=dict(width=0.5, color="white"), fillcolor=ASSET_COLOR[a],
                                     hovertemplate="%{x|%b %Y}: %{y:.0f}%<extra>" + ASSET_NAME[a] + "</extra>"))
        fig.update_layout(height=360, yaxis=dict(range=[0, 100], title="Share of portfolio (%)"),
                          hovermode="x unified")
        st.plotly_chart(fig, width="stretch")
    with t3:
        fig = go.Figure()
        for r in reg.columns:
            fig.add_trace(go.Scatter(x=reg.index, y=reg[r] * 100, name=MOOD.get(r, (r,))[0], stackgroup="one",
                                     line=dict(width=0.5, color="white"), fillcolor=MOOD.get(r, ("", "", "#ccc"))[2]))
        fig.update_layout(height=360, yaxis=dict(range=[0, 100], title="Probability (%)"), hovermode="x unified")
        st.plotly_chart(fig, width="stretch")

st.caption("Data: Yahoo Finance and FRED (OECD), all values in złoty. Code: github.com/Alexodus10000/ppk-ai-allocation")
