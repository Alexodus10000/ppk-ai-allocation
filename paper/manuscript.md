---
title: "Can Machine Learning Beat a PPK Fund? AI Asset Allocation for Polish Savers Moving Beyond Bank Deposits"
author: "Alex Barczak - AI for Finance, Final Capstone (Type A: Free Application)"
date: "December 2026"
---

**Code and data:** https://github.com/Alexodus10000/ppk-ai-allocation. `python run_all.py` reproduces every table and figure. **Live app:** https://ppk-ai-allocation.streamlit.app.

## Abstract

Poles hold half of their financial assets in cash and deposits, and the one investment many of them own, PPK, is a static, home-biased fund. This paper asks whether machine learning can give a first-time investor a better portfolio, in PLN and net of costs, for their IKE/IKZE retirement account. A Gaussian mixture identifies market regimes; ridge regression, a random forest, gradient boosting and a neural network forecast monthly excess returns of Polish and global equities, Polish bonds and gold from 21 features, walk-forward with purged time-series cross-validation, out of sample from January 2016 to October 2026. In a cautious mean-variance optimiser, the pre-specified AI-Ensemble beats a PPK-style 70/30 fund on Sharpe ratio (0.66 vs 0.60), but not significantly, and historical means or naive 1/N do better. With risk capped at the PPK fund's, a variant added after the main results, it earns 10.6% a year against 9.2%, with a maximum drawdown of −13.2% against −24.7% (Sharpe 0.94; bootstrap p = 0.049). A pre-specified replication for German and Italian savers confirms the gain over a home-biased fund (p = 0.009 and 0.041) and the smaller drawdowns, but not over 1/N, and there historical means beat the AI forecasts. Forecasts are weak (pooled out-of-sample R² 0.33%; Diebold–Mariano p ≥ 0.33), and classical AR(1) and volatility-managed alternatives do no better. The value lies in investing at all and in diversified, risk-capped portfolio design; AI forecasting adds no robust value.

---

## 1. Introduction and Business Problem

Poles save, but rarely invest. In 2025, 49% of Polish household financial assets sat in cash and deposits, against 30% in the EU (Eurostat, 2026a); about 70% of Poles hold no investments, yet 29% of non-investors want to start (Kasek, 2026). Deposits lag prices: since 2016 Polish inflation averaged 4.5% a year, against 2.6% for WIBOR after tax (Table 5). Since 2019, PPK has auto-enrolled employees into target-date funds that hold 60–80% in equities, favour Polish stocks and offer no choice. The money an individual controls sits in tax-advantaged IKE and IKZE accounts (about 2 million at end-2025; KNF, 2026), which can hold listed ETFs. They complement PPK: employer (1.5% of salary) and state contributions make staying in PPK worthwhile, so this study compares portfolios, not accounts. **The client of this project is a first-time investor moving deposit savings into such an account.** Two reference points frame their decision: the deposit they hold now, and the PPK fund, the investment many already own and the natural template to copy. Should they copy it, or can a data-driven allocation do better? Polish equities are volatile (19.4% annualised in PLN over 2010–2026, against 11.8% for global equities; Table 1), and the złoty weakens in global sell-offs, deepening the drawdowns in which new investors are most tempted to stop.

**Financial objective.** Construct a monthly-rebalanced, long-only portfolio in PLN for this investor that **maximises the net-of-cost Sharpe ratio and reduces the maximum drawdown relative to a PPK-style 70/30 fund**, the default the investor would otherwise copy. It must respect prudent retail diversification limits: equities ≤ 80% (the PPK ceiling, so the comparison is like-for-like), any single asset ≤ 60%, gold ≤ 20%. Success is defined *ex ante* with five criteria:

1. A higher net Sharpe ratio than the PPK-style benchmark.
2. A smaller maximum drawdown and 5% CVaR than that benchmark.
3. Incremental value over the *same* optimiser fed with naive historical-mean forecasts, isolating the contribution of AI.
4. Robustness across sub-periods, market regimes, trading costs and risk aversion.
5. Statistical significance under a bootstrap test.

Beating the deposit is necessary but uninformative in a decade of positive risk premia; the PPK fund is the binding test.

**Why machine learning, and why not only simpler methods?** Expected returns are plausibly non-linear and state-dependent (momentum behaves differently in calm and stressed markets), which tree ensembles and neural networks capture unaided (Gu, Kelly and Xiu, 2020); a regime model describes the market state (Ang and Bekaert, 2002). Against this, returns have a very low signal-to-noise ratio (Israel, Kelly and Moskowitz, 2020) and naive diversification is hard to beat (DeMiguel, Garlappi and Uppal, 2009). Every AI model is therefore benchmarked against classical alternatives: historical means, ridge, an AR(1) time-series model, 1/N, risk parity, a trend rule and EWMA volatility management.

## 2. Data and Methodology

### 2.1 Data

All data are free and downloaded by the code; a snapshot is committed for exact reproducibility. The investable universe is held from a Polish investor's perspective, unhedged, in PLN:

| Asset | Construction | Source |
|---|---|---|
| Polish equities | iShares MSCI Poland ETF (EPOL) × USD/PLN | Yahoo Finance |
| Global equities | iShares MSCI ACWI ETF × USD/PLN | Yahoo Finance |
| Gold | SPDR Gold Shares (GLD) × USD/PLN | Yahoo Finance |
| Polish government bonds | Synthetic total-return index from the 10-year yield | OECD via FRED |
| Cash | WIBOR 3M | OECD via FRED |

ETF prices are dividend-adjusted closes. The bond return for month *t* is carry plus a duration–convexity price effect: *r = y*₍*t*−1₎/12 − *D*·Δ*y* + ½·*C*·(Δ*y*)², with *D* = 7 and *C* = 60, typical of a broad Polish government bond index. EPOL starts in May 2010, so the monthly sample runs from **June 2010 to October 2026 (197 months)**. Table 1 summarises the data.

*Table 1 - Monthly returns in PLN, June 2010 – October 2026 (`results/tables/table1_data_summary.md`)*

| | Mean (ann., %) | Vol (ann., %) | Min month (%) | Max month (%) | Skew |
|:--|--:|--:|--:|--:|--:|
| Polish equities | 8.92 | 19.36 | −15.67 | 19.03 | −0.04 |
| Global equities (PLN) | 12.18 | 11.79 | −9.28 | 11.86 | 0.07 |
| Polish gov. bonds | 4.13 | 6.68 | −9.55 | 6.16 | −1.05 |
| Gold (PLN) | 9.21 | 17.32 | −13.99 | 15.61 | 0.20 |
| Cash (WIBOR 3M) | 3.28 | 0.58 | 0.02 | 0.63 | 0.34 |

Table 1 holds the central economic fact: Polish equities earned less than global equities at 1.6 times their volatility.

### 2.2 Data challenges: missing values, look-ahead bias and leakage

- **Missing data and alignment.** Holiday gaps in business-day prices are forward-filled for at most five days before month-end sampling; the pipeline stops on any missing or implausible (>50%) monthly return rather than imputing silently.
- **Timing convention.** A feature dated *t* uses only information available at the close of month *t*. The target is the excess return of month *t*+1, and weights chosen at *t* earn month *t*+1 returns. Cash earns the WIBOR known at the start of the month.
- **Averaged yields.** OECD yields are monthly averages. Averaging creates spurious first-order autocorrelation in yield changes (Working, 1960), which would make bond returns look predictable. Every yield-based feature and the bond's own return history are **lagged one extra month**.
- **Non-stationarity.** Features are returns, changes, spreads, volatilities and drawdowns, not price levels; the two level variables (VIX, 10-year yield) are standardised within each training window, and annual re-estimation adapts to structural change.
- **Leakage tests.** Automated tests (`tests/test_pipeline.py`) check that:
  - features dated *t* are identical when all data after *t* is deleted;
  - the target equals the next month's excess return;
  - cross-validation folds are ordered and purged;
  - the backtest applies weights to the following month;
  - the external-validation data and the volatility-managed benchmark pass the same look-ahead check.

### 2.3 Feature engineering

Each (month, asset) observation has 21 inputs, giving a panel of 739 observations:

- **Six asset-specific features:** 1-, 3- and 12-month momentum; 6- and 12-month volatility; drawdown from the 12-month high.
- **Eleven market-state features:** VIX level and change; Polish realised volatility; USD/PLN and EUR/PLN changes; the Polish 10-year yield and its change; the term and Poland–US spreads; the 3-month WIBOR change.
- **Three regime probabilities.**
- **Asset-identity dummies.**

Pooling the four assets quadruples the training data.

### 2.4 Models

**Unsupervised regimes.** A three-state Gaussian mixture (full covariance), a soft-clustering alternative to Hamilton's (1989) Markov-switching model, is fitted on five standardised stress variables: VIX, Polish equity volatility, the 3-month USD/PLN change, the change in the Polish yield and the term spread. States are ordered by mean VIX so labels stay comparable across re-estimations, and their probabilities enter the supervised models as features. Ex post, the profiles (Table 11) read as *Calm*, *Rising rates* (yields up, steep curve) and *Stress* (high VIX and Polish volatility, inverted curve).

**Supervised forecasts** of next-month excess returns:

- **HIST:** the expanding-window historical mean of each asset (naive benchmark).
- **AR:** a per-asset AR(1), the OLS regression of next-month excess return on this month's return (classical time-series benchmark).
- **RIDGE:** standardised linear regression with L2 shrinkage (classical benchmark).
- **RF:** a random forest of 300 trees, 50% feature subsampling, shallow depth.
- **GBM:** gradient-boosted trees with Huber loss, learning rate 0.02, subsample 0.7. The Huber loss is robust to crash months.
- **MLP:** a feed-forward neural network with L2 penalty and early stopping, averaged over five seeds (its early-stopping set is drawn at random, not by date: a minor leakage risk). With about 200 months per asset, an LSTM would be over-parameterised.
- **ENS:** the equal-weight average of RF, GBM and MLP. **It was designated the main strategy before any out-of-sample result was examined.**

### 2.5 Validation and hyper-parameter tuning

At each re-estimation date *T* (every December from 2015 to 2025), models are trained on all observations whose targets are known by *T* (215 to 695) and forecast the next twelve months. Hyper-parameters are chosen inside each training window by an expanding **four-fold time-series cross-validation that splits on dates, not rows, purged and embargoed by one month** (López de Prado, 2018). The grids are:

- Ridge: α ∈ {1, 10, 100, 1000}
- RF: depth ∈ {2, 4} × minimum leaf ∈ {10, 30}
- GBM: depth ∈ {1, 2} × trees ∈ {100, 300}
- MLP: architecture ∈ {(8), (32, 16)} × L2 ∈ {0.1, 1}

Cross-validation consistently selects the most regularised settings (Annex), itself a sign that the signal is weak. Seeds are fixed throughout.

### 2.6 Portfolio construction

At each month-end the optimiser solves

  max_w  w′μ̂ − (γ/2) w′Σ̂w − τ‖w − w₋₁‖²

subject to: long-only weights; Σw ≤ 1, with the rest in cash; equities ≤ 80%; each asset ≤ 60%; gold ≤ 20%. Here μ̂ are the model forecasts and Σ̂ is the Ledoit–Wolf (2004) shrunk covariance of the last 60 months. The parameters are γ = 5 for risk aversion and τ = 0.05, a quadratic turnover penalty that damps noise-driven trading. All parameters were fixed before the backtest and are varied only as robustness checks. Transaction costs of **25 bp per unit of one-way turnover**, a realistic retail level, are charged on trades measured against drifted weights.

### 2.7 Benchmarks and metrics

The benchmarks are:

- **PPK 70/30:** 40% Polish equities, 30% global equities, 30% Polish bonds. This stylises a long-dated PPK fund.
- **60/40**
- **Equal weight (1/N)** across the four risky assets
- **Risk parity:** inverse 12-month volatility
- **Trend-filtered PPK:** time-series momentum (Moskowitz, Ooi and Pedersen, 2012); an asset is held only if its 12-month return beats cash.
- **Cash**
- **MV-Historical:** the identical optimiser fed with historical means.
- **Vol-managed PPK:** the PPK mix scaled down whenever an EWMA (RiskMetrics, an integrated GARCH) forecast of its volatility exceeds its running average (Moreira and Muir, 2017): a classical model that forecasts risk instead of returns.

Metrics are CAGR, volatility, Sharpe and Sortino ratios (excess over WIBOR), maximum drawdown, monthly 5% CVaR and turnover. Sharpe differences are tested with a paired stationary bootstrap (Politis and Romano, 1994; 5,000 resamples, mean block 6 months). Forecasts are scored by out-of-sample R² against the historical mean (Campbell and Thompson, 2008) and Diebold–Mariano tests (Newey–West variance, Harvey–Leybourne–Newbold correction). Deflated Sharpe ratios (Bailey and López de Prado, 2014) correct for the fifteen strategies tried.

## 3. Empirical Results

### 3.1 Forecast accuracy

*Table 2 - Out-of-sample R² vs. historical mean (%), Jan 2016 – Oct 2026 (`table2_oos_r2.md`)*

| Model | All assets | Polish eq. | Global eq. | PL bonds | Gold |
|:--|--:|--:|--:|--:|--:|
| AR(1) | −0.69 | −1.09 | 0.12 | −2.58 | −0.06 |
| RIDGE | 0.44 | 0.89 | 1.24 | −2.68 | −0.14 |
| RF | 0.18 | **2.33** | −1.60 | −7.03 | −0.77 |
| GBM | 0.05 | 1.91 | −1.78 | −3.01 | −1.35 |
| MLP | −1.27 | −0.73 | −1.95 | −9.56 | 0.18 |
| ENS | 0.33 | 1.59 | −0.89 | −4.73 | 0.08 |

Predictability is small and uneven, as in Gu, Kelly and Xiu (2020). Tree models find signal in **Polish equities** (R² 1.6–2.3%), a less efficient emerging market; every model loses on **Polish bonds**, where the 2022 inflation shock broke a decade of falling yields.

*Table 3 - Diebold–Mariano tests vs historical mean, pooled (`table2c_diebold_mariano.md`)*

| | AR(1) | RIDGE | RF | GBM | MLP | ENS |
|:--|--:|--:|--:|--:|--:|--:|
| DM statistic | −0.73 | 0.45 | 0.14 | 0.03 | −0.58 | 0.23 |
| p-value | 0.77 | 0.33 | 0.44 | 0.49 | 0.72 | 0.41 |

No model is significantly more accurate than the historical mean, and the classical AR(1) is the least accurate (R² −0.69%). Hit rates of about 55% barely beat the naive 54%, so weak forecasts can add value only through sizing and risk control.

### 3.2 Portfolio performance

*Table 4 - Net-of-cost performance, Jan 2016 – Oct 2026, 130 months (`table3_performance_net.md`)*

| Strategy | CAGR % | Vol % | Sharpe | Sortino | Max DD % | CVaR 5% | Turnover/yr |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **AI-Ensemble (main)** | 7.47 | 6.39 | 0.66 | 1.07 | −17.37 | −3.58 | 0.83 |
| AI-Ensemble (PPK risk)† | **10.63** | 7.69 | **0.94** | 1.71 | −13.23 | −3.73 | 0.80 |
| MV-Historical (PPK risk)† | 9.14 | 8.06 | 0.73 | 1.23 | −15.08 | −3.90 | 0.31 |
| AR(1) (PPK risk)† | 9.21 | 7.91 | 0.74 | 1.27 | −12.07 | −3.86 | 0.76 |
| AI-MLP | 9.47 | 7.66 | 0.80 | 1.33 | −13.72 | −4.30 | 1.35 |
| AI-GradientBoosting | 6.47 | 6.21 | 0.53 | 0.84 | −19.15 | −3.51 | 0.88 |
| AI-RandomForest | 6.59 | 6.06 | 0.56 | 0.89 | −20.44 | −3.49 | 0.64 |
| AI-Ridge | 7.09 | 6.80 | 0.57 | 0.92 | −19.14 | −3.73 | 0.70 |
| MV-Historical | 9.17 | 8.03 | 0.73 | 1.24 | −14.28 | −3.90 | 0.29 |
| **PPK 70/30** | 9.16 | 10.28 | 0.60 | 0.92 | −24.74 | −6.11 | 0.28 |
| 60/40 | 8.17 | 8.75 | 0.58 | 0.90 | −22.90 | −5.09 | 0.27 |
| Equal weight (1/N) | 10.03 | 7.75 | **0.86** | 1.49 | −14.66 | −3.92 | 0.31 |
| Risk parity | 6.86 | 6.15 | 0.59 | 0.96 | −18.02 | −3.24 | 0.80 |
| Trend-filtered PPK | 7.66 | 5.82 | 0.74 | 1.17 | −10.89 | −3.38 | 1.51 |
| Vol-managed PPK (EWMA) | 8.26 | 8.49 | 0.60 | 0.91 | −18.05 | −5.14 | 0.31 |
| Cash (WIBOR) | 3.25 | 0.67 | – | – | 0.00 | 0.02 | 0.00 |

† Variant with ex-ante volatility capped at the PPK fund's, added after the main results (Section 3.3).

![Figure 1 - Cumulative net wealth of PLN 100](../results/figures/fig1_cumulative_wealth.png)

![Figure 2 - Drawdowns](../results/figures/fig2_drawdowns.png)

Against the PPK-style fund, the AI-Ensemble meets criteria 1 and 2: a higher Sharpe ratio (0.66 vs 0.60), 38% lower volatility, a drawdown 7.4 points smaller and a monthly CVaR 2.5 points lower (Figure 2). The price is a 1.7-point lower CAGR (Figure 1), because the optimiser held only 28% in equities (Figure 3). The MLP dominates the PPK fund on every metric, but selecting it after the fact would be data snooping.

Criterion 3 is **not** met: the identical optimiser with historical means reaches a Sharpe ratio of 0.73 and naive 1/N 0.86, the best pre-specified strategy. Diversifying away from the home-biased mix accounts for the whole improvement: MV-Historical holds almost no Polish equities (0.5% on average) and 58% in global equities. Volatility-managing the PPK fund does not help (Sharpe 0.60): its weakness is home bias, not poor risk timing.

![Figure 3 - AI-Ensemble allocation through time](../results/figures/fig3_weights_ai_ensemble.png)

*Table 5 - 500 zł paid in each month, January 2016 – October 2026; today's money uses the Polish HICP (Eurostat, 2026b), up 61% (`table11_savings_real.md`)*

| | Deposit (after tax) | PPK 70/30 | 1/N | AI-Ensemble | AI-Ens. (PPK risk)† |
|:--|--:|--:|--:|--:|--:|
| Final value (zł) | 78,103 | 121,503 | 125,222 | 106,083 | 133,594 |
| Real gain, today's zł | −9,040 | 34,360 | 38,079 | 18,940 | 46,451 |

For a saver, the decision to invest at all dominates: 500 zł a month in a deposit lost 9,040 zł of purchasing power, while every portfolio gained (Table 5).

### 3.3 Statistical significance

*Table 6 - Bootstrap tests of Sharpe-ratio differences (`table4_sharpe_tests.md`)*

| Comparison | ΔSharpe | 90% CI | p (one-sided) |
|:--|--:|:--:|--:|
| AI-Ensemble vs PPK 70/30 | +0.07 | [−0.30, 0.51] | 0.42 |
| AI-Ensemble vs MV-Historical | −0.07 | [−0.35, 0.26] | 0.69 |
| AI-Ensemble vs 1/N | −0.20 | [−0.49, 0.13] | 0.88 |
| AI-MLP vs PPK 70/30 | +0.21 | [−0.11, 0.51] | 0.14 |
| MV-Historical vs PPK 70/30 | +0.14 | [−0.29, 0.55] | 0.30 |
| AI-Ens. (PPK risk)† vs PPK 70/30 | +0.35 | [0.03, 0.69] | 0.049 |
| AI-Ens. (PPK risk)† vs MV-Hist. (PPK risk)† | +0.21 | [−0.02, 0.48] | 0.09 |
| AI-Ens. (PPK risk)† vs 1/N | +0.08 | [−0.16, 0.33] | 0.32 |
| AI-Ens. (PPK risk)† vs AR(1) (PPK risk)† | +0.20 | [−0.05, 0.49] | 0.13 |
| Vol-managed PPK vs PPK 70/30 | +0.01 | [−0.10, 0.12] | 0.44 |

With 130 months, no pre-specified Sharpe difference is significant, so criterion 5 fails: a Sharpe gap of 0.2 cannot be distinguished from luck.

*Table 7 - Deflated Sharpe ratios, 15 strategies tried (`table4b_deflated_sharpe.md`)*

| | AI-Ensemble | AI-Ens. (PPK risk) | AI-MLP | MV-Historical | 1/N | PPK 70/30 |
|:--|--:|--:|--:|--:|--:|--:|
| Sharpe | 0.66 | 0.94 | 0.80 | 0.73 | 0.86 | 0.60 |
| DSR | 0.93 | 0.99 | 0.97 | 0.96 | 0.98 | 0.89 |

The deflated Sharpe ratio is the probability that the true Sharpe beats the best of fifteen skill-less strategies (luck hurdle 0.22). The pre-specified AI-Ensemble falls short of 95%; even PPK scores 0.89, reflecting the decade's risk premia, not skill.

**A risk-capped variant (added after the main results).** With γ = 5 the optimiser takes far less risk than the PPK fund (28% equities), so a saver comparing growth sees a loss. A natural product design instead maximises the forecast return each month subject to an ex-ante volatility no higher than the PPK portfolio's. It adds no free parameter: τ = 0.05, the constraints and the covariance window are inherited unchanged, and the cap is set by the benchmark itself, so nothing was tuned. The cap is a ceiling, not a target: it binds in only 5% of months, because the turnover penalty slows trading (ex-ante volatility 7.7% against 9.8%; Table 9). The variant earns 10.6% a year against 9.2%, with a −13.2% drawdown (Sharpe 0.94), and beats the same rule fed with historical means (9.1%; Table 4) or AR(1) forecasts (Sharpe 0.74; p = 0.13). It wins in three of four sub-periods, survives 100 bp costs (Sharpe 0.86) and has the highest deflated Sharpe ratio (0.99). Being post hoc, it is tested out of sample in Section 3.5.

### 3.4 Robustness

*Table 8 - Sharpe ratio by sub-period (`table5_subperiod_sharpe.md`)*

| Period | AI-Ensemble Sharpe | PPK Sharpe |
|:--|--:|--:|
| 2016–19 | 1.23 | 0.77 |
| 2020–21 | 0.90 | 0.56 |
| 2022 | −0.96 | −1.18 |
| 2023–26 | 1.37 | 1.72 (PPK wins in the equity rally) |

**Sub-periods.** The AI-Ensemble beats the PPK fund's Sharpe ratio in three of four periods (Table 8), and its drawdown is smaller in every period, most in the crises: −5.3% vs −15.0% in COVID and −13.4% vs −20.6% in 2022.

**Transaction costs (Figure 4).** The AI strategies trade three times as much as static mixes. At 100 bp the AI-Ensemble's Sharpe ratio (0.56) falls below the PPK fund's (0.58); its advantage holds only below roughly 90 bp.

![Figure 4 - Cost sensitivity](../results/figures/fig6_cost_sensitivity.png)

**Risk aversion and turnover penalty.** The AI-Ensemble's Sharpe ratio is 0.78 with γ = 2 and 0.50 with γ = 10. Without a turnover penalty it drops to 0.49 while MV-Historical rises to 0.80: noisy ML forecasts need the penalty.

*Table 9 - Risk-capped variant vs turnover penalty τ (`table7b_risk_budget_tau.md`)*

| τ | 0 | 0.02 | 0.05 | 0.1 | 0.2 |
|:--|--:|--:|--:|--:|--:|
| Sharpe | 0.63 | 0.94 | 0.94 | 0.75 | 0.71 |
| CAGR % | 8.57 | 11.50 | 10.63 | 8.68 | 8.10 |
| Max DD % | −18.5 | −14.9 | −13.2 | −15.3 | −14.1 |
| Cap binds, % of months | 37 | 18 | 5 | 0 | 0 |

For the variant (Table 9), Sharpe stays at or above the PPK fund's 0.60 at every τ, but beats 1/N (0.86) only for τ between 0.02 and 0.05: its advantage over 1/N is fragile.

### 3.5 External validation: German and Italian savers

To test the post-hoc variant where it could not have been tuned, I committed the code, data and three hypotheses to the repository (`src/ppk/external.py`) before running it. The frozen pipeline, with identical features, grids, γ, τ, constraints, costs and test period, is run for a German and an Italian saver in euros, using each country's MSCI ETF, 10-year bond and 3-month rate, against the same home-biased 70/30 fund. Italy, like Poland, combines volatile home equities with risky sovereign bonds.

*Table 10 - Pre-specified external validation, net of costs, Jan 2016 – Oct 2026 (`table12_external_validation.md`)*

| Strategy | DE Sharpe | DE CAGR % | DE Max DD % | IT Sharpe | IT CAGR % | IT Max DD % |
|:--|--:|--:|--:|--:|--:|--:|
| AI-Ensemble (risk-capped) | 0.86 | 9.3 | −16.0 | 0.92 | 9.7 | −14.5 |
| MV-Historical (risk-capped) | **1.00** | 10.9 | −15.7 | **1.15** | 11.4 | −12.9 |
| AI-Ensemble (γ = 5) | 0.85 | 6.7 | −14.1 | 0.84 | 7.2 | −12.5 |
| Home-biased 70/30 | 0.56 | 6.1 | −20.0 | 0.67 | 8.0 | −18.5 |
| Equal weight (1/N) | 0.88 | 7.8 | −13.5 | 0.98 | 9.1 | −12.9 |

Two hypotheses hold: the risk-capped AI-Ensemble beats the home-biased fund's Sharpe ratio in both markets (H1; p = 0.009 and 0.041) with smaller drawdowns (H3). H2 fails: it does not beat 1/N (p = 0.59 and 0.66). The forecasts lose: pooled R² is −1.7% and −2.1%, and historical means under the same cap beat the AI in both markets. What transfers is the portfolio design, diversification under a risk ceiling, not the return forecasts.

### 3.6 Regimes and interpretability

![Figure 5 - Out-of-sample regimes](../results/figures/fig4_regimes.png)

*Table 11 - Regime profiles, out-of-sample decision months (`table8_regime_profile.md`)*

| Regime | Months | VIX | Δ PL 10Y (pp) | Term spread | Next-month PL equity % | Next-month PL bonds % |
|:--|--:|--:|--:|--:|--:|--:|
| Calm | 71 | 18.4 | −0.06 | 0.52 | 0.83 | 0.70 |
| Rising rates | 52 | 17.7 | +0.15 | 1.20 | 1.05 | −0.23 |
| Stress | 8 | 23.4 | −0.02 | −0.33 | 3.22 | −1.84 |

The regimes are interpretable (Kritzman, Page and Turkington, 2012): *Rising rates* months precede negative bond returns. *Stress* months are rare (eight, including March and September 2022; Figure 5) and are followed by poor bond and gold returns but strong Polish equity rebounds. The model fitted on 2010–2019 labelled March 2020 as *Calm*: a Gaussian mixture assigns points far outside its training data to its widest component.

Permutation importance on out-of-sample data (Figure 6) shows what drives the ensemble's forecasts:

- **The VIX** (0.66% MSE increase when permuted) and **the 1-month USD/PLN change** (0.59%) matter most: global risk appetite and the złoty drive a PLN investor's returns.
- Regime probabilities add little once VIX is included (0.03%).
- Polish realised volatility *hurts* out of sample (−0.89%), a sign of residual overfitting.

![Figure 6 - Permutation importance](../results/figures/fig5_feature_importance.png)

### 3.7 Error analysis

The ensemble's main failure is 2022: trained on a decade of falling yields, it held **56% in bonds through 2022** while the Polish 10-year yield rose from 3.3% to 7.8%. After *Stress* months it de-risked and earned −7.4% annualised excess return, against +6.6% for the PPK fund, which stayed invested through the rebound. Eight stress months are too few to learn from. The risk-capped variant, which stays more invested, avoids both errors (34% in bonds during 2022; +8.7% after stress).

## 4. Conclusion and Implementation Risks

Table 12 separates what is robust from what is not. Investing at all matters most: a deposit lost purchasing power while every portfolio gained. **Diversifying away from the home bias under a risk ceiling** is the robust gain: it beat the home-biased fund in Poland, Germany and Italy, and in Poland cut the worst drawdown from −25% to between −13% and −15%. AI return forecasts are not robust: weak in Poland, worse than historical means in Germany and Italy, and the Polish variant's edge over 1/N appears only for τ of 0.02–0.05. The recommendation is to keep PPK and invest further savings in a diversified portfolio capped at PPK's risk; the forecasting layer is optional and unproven. The dashboard turns this into a monthly plan in złoty, with the cost of staying in a deposit, the IKE/IKZE tax benefit and the 1/N alternative.

*Table 12 - Scorecard against the five ex-ante success criteria*

| Criterion | AI-Ensemble, γ = 5 (pre-specified) | Risk-capped variant, Poland (post hoc) | Risk-capped variant, DE and IT (pre-specified) |
|:--|:--|:--|:--|
| 1. Higher Sharpe than home-biased fund | Yes (0.66 vs 0.60) | Yes (0.94 vs 0.60) | Yes (0.86 vs 0.56; 0.92 vs 0.67) |
| 2. Smaller drawdown | Yes (−17.4% vs −24.7%) | Yes (−13.2% vs −24.7%) | Yes (−16.0% vs −20.0%; −14.5% vs −18.5%) |
| 3. Beats same optimiser with historical means | No (0.66 vs 0.73) | Yes (0.94 vs 0.73; p = 0.09) | No (0.86 vs 1.00; 0.92 vs 1.15) |
| 4. Robust to periods, costs, parameters | Partly (3 of 4 periods; fails above 90 bp) | Partly (3 of 4 periods; 1/N edge only for τ 0.02–0.05) | Not tested |
| 5. Significant (bootstrap) | No (p = 0.42) | Borderline (p = 0.049) | Yes (p = 0.009; 0.041) |

**Implementation risks.**

- **Overfitting and model selection.** The best performer (MLP) was not the pre-specified one, and picking it would overstate expected performance (Table 7). The external test shows the danger: forecasts that helped in Poland hurt in Germany and Italy.
- **Data limitations.**
  - The bond index is synthetic and built from averaged yields, so it understates bond volatility and may explain the large bond weights.
  - The ETFs are US-listed proxies, which EU retail investors cannot buy (PRIIPs); UCITS equivalents and a real bond fund would add tracking differences.
  - No ETF tracks the long-dated Polish bond index; inflation-linked retail savings bonds (EDO), eligible for IKE, are the practical substitute and a missing benchmark.
  - The sample has only about one decade out of sample and few stress episodes.
- **Horizon and structural breaks.** There is no age-based glide path, and shocks such as 2022 lie outside the training distribution.
- **Computational cost.** Trivial: the full study, external validation included, runs in about five minutes on a laptop.
- **Regulation and scope.** PPK funds could not adopt the tool, since the law fixes their equity share. Personalised advice would require MiFID II suitability assessments; ESMA (2024) keeps firms responsible for AI-supported decisions.

Future work: richer risk forecasts (GARCH on daily data), EDO bonds as an asset, and testing on post-2026 data.

## References

- Ang, A., & Bekaert, G. (2002). International asset allocation with regime shifts. *Review of Financial Studies*, 15(4).
- Bailey, D. H., & López de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias, backtest overfitting and non-normality. *Journal of Portfolio Management*, 40(5).
- Campbell, J. Y., & Thompson, S. B. (2008). Predicting excess stock returns out of sample. *Review of Financial Studies*, 21(4).
- DeMiguel, V., Garlappi, L., & Uppal, R. (2009). Optimal versus naive diversification. *Review of Financial Studies*, 22(5).
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3).
- ESMA (2024). Public statement on the use of artificial intelligence in the provision of retail investment services, 30 May 2024.
- Eurostat (2026a). Households – statistics on financial assets and liabilities. *Statistics Explained*.
- Eurostat (2026b). Harmonised index of consumer prices, monthly data, Poland (prc_hicp_minr, 2025 = 100).
- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5).
- Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica*, 57(2).
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2).
- Israel, R., Kelly, B., & Moskowitz, T. (2020). Can machines "learn" finance? *Journal of Investment Management*, 18(2).
- Kasek, L. (2026). How Polish households are saving and investing in 2026. *ING Think*.
- KNF (2026). Individual retirement accounts (IKE) and individual retirement security accounts (IKZE): data at end-2025. Polish Financial Supervision Authority.
- Kritzman, M., Page, S., & Turkington, D. (2012). Regime shifts: implications for dynamic strategies. *Financial Analysts Journal*, 68(3).
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2).
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Moreira, A., & Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance*, 72(4).
- Moskowitz, T., Ooi, Y. H., & Pedersen, L. H. (2012). Time series momentum. *Journal of Financial Economics*, 104(2).
- Newey, W., & West, K. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3).
- Politis, D., & Romano, J. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428).
- Rapach, D., & Zhou, G. (2020). Time-series and cross-sectional stock return forecasting: new machine learning methods. In *Machine Learning for Asset Management*.
- Working, H. (1960). Note on the correlation of first differences of averages in a random chain. *Econometrica*, 28(4).

## Use of Generative AI

In line with the course policy: Claude (Anthropic), used via Claude Code, assisted with writing and debugging the Python code, generating figures and tables, and drafting and editing this manuscript. All design decisions were made by the author: the problem, the Polish market focus, the asset universe, the benchmarks and the choice of the main strategy. The author reviewed, ran and verified all code and results and is responsible for the content.

## Annex

- **A1. Hyper-parameters selected at each refit:** `results/tables/annex_hyperparameters.md`.
- **A2. Gross-of-cost performance:** `results/tables/table3b_performance_gross.md`.
- **A3. Sub-period drawdowns, cost and risk-aversion sensitivity, regime-conditional returns, feature importance:** `table5b`, `table6`, `table7`, `table9` and `table10` in `results/tables/`.
- **A4. MV-Historical allocation through time:** `results/figures/fig3b_weights_mv_hist.png`.
- **A5. External-validation tests and pre-specified hypotheses:** `results/tables/table12b_external_tests.md`, `src/ppk/external.py`.
