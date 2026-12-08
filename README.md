# PPK AI Allocator

**Can machine learning beat a PPK fund? AI asset allocation for Polish savers moving beyond bank deposits, in złoty.**

Poles save, but rarely invest: in 2025, 49% of Polish household financial assets sat in cash and deposits, against 30% in the EU (Eurostat), and about 70% of Poles hold no shares, bonds, funds or ETFs, although 29% of non-investors say they want to start (ING Think / IPSOS, 2026). Deposits have not kept pace with prices: since 2016, 500 zł a month in a deposit (WIBOR 3M after tax) lost about 9,000 zł of buying power. In PPK, savers cannot choose what their fund buys. In their own IKE / IKZE retirement accounts they can. This project builds an AI allocation for a first-time investor's money and explains it in plain language and in złoty, against the PPK default they already know. It complements PPK rather than replacing it: employer and state contributions make staying in PPK worthwhile, so the study compares portfolios, not accounts.

Capstone project for *AI for Finance* (Prof. Josep Gisbert), Type A (free application).
The manuscript is in [`paper/manuscript.md`](paper/manuscript.md) (also as [PDF](paper/manuscript.pdf) and [Word](paper/manuscript.docx)).

## What it does

A monthly, long-only portfolio of Polish equities, global equities, Polish government bonds, gold and cash,
all in PLN, built for a long-horizon individual investor saving in IKE / IKZE accounts:

1. **Unsupervised learning** (Lecture 4): a Gaussian-mixture model labels market regimes (calm / rising rates / stress)
   from VIX, Polish equity volatility, USD/PLN, Polish yield changes and the yield curve.
2. **Supervised learning** (Lectures 2, 3, 6): ridge regression, random forest, gradient boosting and a neural network (MLP),
   plus an ensemble, forecast each asset's next-month excess return from 21 features.
3. **Portfolio construction**: forecasts go into a cost-aware mean-variance optimiser with retail diversification limits
   (equity ≤ 80%, the PPK ceiling, so the comparison is like-for-like; any asset ≤ 60%; gold ≤ 20%).
4. **Evaluation** (Lecture 5): walk-forward backtest from January 2016 to October 2026, net of transaction costs, against
   a PPK-style 70/30 fund, 60/40, 1/N, risk parity, a trend filter, cash, and the same optimiser fed with
   historical means. The evaluation includes bootstrap Sharpe tests, Diebold–Mariano forecast tests, deflated
   Sharpe ratios and robustness checks across
   sub-periods, regimes, costs and risk aversion. A risk-capped variant, added after the main results and reported
   as such, maximises the forecast return with ex-ante risk capped at the PPK fund's (the cap binds in about 5% of
   months), with a sensitivity analysis over the turnover penalty τ (Table 7b).

Validation is walk-forward with purged, date-based time-series cross-validation; no model sees future data
(`tests/test_pipeline.py` checks this).

## The app, for everyday savers

`streamlit run app/streamlit_app.py` opens a plain-language dashboard (finance terms shown in brackets) for a
saver moving money from a bank deposit into an IKE / IKZE account:

- **Your situation**: years until retirement, monthly savings and the savings you move in now.
- **Pick a risk level**: *No more risk than PPK* (the AI aims for the most growth but may never take more risk than
  a PPK-style fund; the cap is a ceiling, not a target) or *Calmer* (80% of PPK's risk). Like a target-date PPK fund, *Calmer* is
  recommended when retirement is less than 15 years away.
- **What this means for you**: yearly growth, smaller falls, a smoother ride and growth per unit of risk, each
  compared with a PPK-style fund. With no more risk than PPK the AI mix grew 10.6% a year vs 9.2%, with a worst
  fall of −13% vs −25% (Jan 2016 – Oct 2026, after costs).
- **Monthly savings simulator**: how your złoty would have grown since 2016 with the AI mix vs a PPK-style fund
  vs a bank deposit (WIBOR 3M after the 19% tax on interest) and vs a simple no-AI equal split, which shows how much
  of the gain is diversification and how much the AI adds; plus the worst setback, the months it took to recover, and
  every result **in today's money** (Eurostat HICP), which shows the deposit losing buying power.
- **Tax bonus of IKE / IKZE**: the 19% capital-gains tax an IKE avoids on your simulated gains, and the yearly
  IKZE tax refund at your income-tax rate (2026 limits: IKE 28,260 zł, IKZE 11,304 zł or 16,956 zł if self-employed).
- **Suggested mix for next month**, in % and in zł of your monthly amount, plus the current **market mood** (regime).
- A **Keep your PPK** note, **how to start** in three steps, and the honest limits of the results.
- An **expert view** (sidebar and expanders) with the full statistics, the model choice and the cost settings.

## Reproduce everything

```bash
git clone https://github.com/Alexodus10000/ppk-ai-allocation.git
cd ppk-ai-allocation
python -m venv .venv && source .venv/bin/activate     # or: conda create -n ppk python=3.13
pip install -r requirements.txt
python run_all.py          # ~2 minutes; writes results/tables, results/figures, results/app
python -m pytest -q        # leakage, timing and statistics tests
streamlit run app/streamlit_app.py                    # interactive dashboard
```

`run_all.py` uses the raw data snapshot committed in `data/raw/`, so results reproduce exactly.
`python run_all.py --refresh` downloads fresh data from Yahoo Finance, FRED and Eurostat instead; later data
revisions may change the numbers slightly.

## Repository map

| Path | Content |
|---|---|
| `run_all.py` | Single entry point: data → features → models → backtests → tables/figures → app data |
| `src/ppk/config.py` | Every parameter of the study (sample, constraints, costs, CV, seeds) |
| `src/ppk/data.py` | Download, caching, cleaning, PLN conversion, synthetic bond index, HICP prices |
| `src/ppk/features.py` | Feature engineering with explicit look-ahead safeguards |
| `src/ppk/models.py` | Regime model, forecasting models, purged time-series CV, walk-forward loop, importance |
| `src/ppk/portfolio.py` | Optimiser, benchmark rules, cost-aware backtest |
| `src/ppk/metrics.py` | Sharpe, Sortino, drawdowns, CVaR, turnover, bootstrap Sharpe test, Diebold–Mariano, deflated Sharpe |
| `src/ppk/report.py` | Figures and tables |
| `app/streamlit_app.py` | Consumer dashboard: risk profiles, savings simulator (vs PPK and a bank deposit), IKE/IKZE tax bonus, next-month mix; expert re-optimisation |
| `tests/test_pipeline.py` | Tests that features do not use future data and that backtest timing is correct |
| `paper/manuscript.md` | Manuscript |

### Manuscript ↔ code

| Manuscript item | File produced by `run_all.py` |
|---|---|
| Table 1 Data summary | `results/tables/table1_data_summary.md` |
| Table 2 Forecast accuracy | `results/tables/table2_oos_r2.md`, `table2b_forecast_accuracy_pooled.md` |
| Table 2c Diebold–Mariano tests | `results/tables/table2c_diebold_mariano.md` |
| Table 3 Portfolio performance | `results/tables/table3_performance_net.md` (gross: `table3b`) |
| Table 4 Sharpe tests | `results/tables/table4_sharpe_tests.md` |
| Table 4b Deflated Sharpe ratios | `results/tables/table4b_deflated_sharpe.md` |
| Table 5 Sub-periods | `results/tables/table5_subperiod_sharpe.md`, `table5b_subperiod_maxdd.md` |
| Table 6 Costs, Table 7 risk aversion | `table6_cost_sensitivity.md`, `table7_risk_aversion_sensitivity.md` |
| Table 7b Risk-capped variant vs τ | `table7b_risk_budget_tau.md` |
| Tables 8–9 Regimes | `table8_regime_profile.md`, `table9_regime_conditional_excess_return.md` |
| Table 10 Feature importance | `table10_permutation_importance.md` |
| Figures 1–6 | `results/figures/fig1_…png` to `fig6_…png` |
| Table 11 Savings in today's money | `table11_savings_real.md` |
| Annex hyper-parameters | `results/tables/annex_hyperparameters.md` |

## Data sources (all free)

| Series | Source | Ticker / ID |
|---|---|---|
| Polish equities | iShares MSCI Poland ETF, Yahoo Finance | `EPOL` × USD/PLN |
| Global equities | iShares MSCI ACWI ETF, Yahoo Finance | `ACWI` × USD/PLN |
| Gold | SPDR Gold Shares, Yahoo Finance | `GLD` × USD/PLN |
| FX, volatility | Yahoo Finance | `USDPLN=X`, `EURPLN=X`, `^VIX` |
| Polish 10Y yield (synthetic bond index) | OECD via FRED | `IRLTLT01PLM156N` |
| WIBOR 3M (cash) | OECD via FRED | `IR3TIB01PLM156N` |
| US 10Y yield | OECD via FRED | `IRLTLT01USM156N` |
| Polish consumer prices (HICP) | Eurostat | `prc_hicp_minr`, PL, all items, 2025 = 100 |

## Disclaimer

Research prototype for an academic course. Not investment advice. Past performance does not guarantee future results.
