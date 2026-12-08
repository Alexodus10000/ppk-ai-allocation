---
title: "Can Machine Learning Beat a PPK Fund? AI Asset Allocation for Polish Savers Moving Beyond Bank Deposits"
author: "Alex Barczak - AI for Finance, Final Capstone (Type A: Free Application)"
date: "December 2026"
---

**Code and data:** https://github.com/Alexodus10000/ppk-ai-allocation. `python run_all.py` reproduces every table and figure.

## Abstract

Poles hold half of their financial assets in cash and deposits, and the one investment many of them own, PPK, is a static, home-biased fund they cannot steer. This paper asks whether machine learning can give a first-time investor a better portfolio, in PLN and net of costs, for the retirement money they control in IKE/IKZE accounts. I build a monthly long-only allocation across Polish and global equities, Polish government bonds, gold and cash. A Gaussian mixture identifies market regimes; ridge regression, a random forest, gradient boosting and a neural network forecast next-month excess returns from 21 features. Everything is estimated walk-forward with purged time-series cross-validation on free data, out of sample from January 2016 to October 2026. In a cautious mean-variance optimiser, the pre-specified AI-Ensemble beats a PPK-style 70/30 fund on Sharpe ratio (0.66 vs 0.60) and cuts volatility by 38%, but earns 1.7 pp less a year; the gain is not significant, and historical means or naive 1/N do better. With its risk instead capped at the PPK fund's, a variant added after the main results, the AI-Ensemble earns 10.6% a year against 9.2%, with a maximum drawdown of −13.2% against −24.7% (Sharpe 0.94; bootstrap p = 0.049; deflated Sharpe 0.99), but its edge over 1/N depends on the turnover penalty. Return forecasts are weak (pooled out-of-sample R² 0.33%; Diebold–Mariano p ≥ 0.33). Most of the value comes from investing at all and diversifying away from the PPK home bias; AI's own contribution remains unconfirmed.

---

## 1. Introduction and Business Problem

Poles save, but rarely invest. In 2025, 49% of Polish household financial assets sat in cash and deposits, against 30% in the EU (Eurostat, 2026a); about 70% of Poles hold no shares, bonds, funds or ETFs, yet 29% of non-investors want to start (Kasek, 2026). Deposits have not kept pace with prices: since 2016 Polish inflation averaged 4.5% a year, against 2.6% for WIBOR after tax (Table 11). Since 2019, PPK has auto-enrolled employees into target-date funds that hold 60–80% in equities, favour Polish stocks and offer no choice. The money an individual does control sits in the voluntary, tax-advantaged IKE and IKZE accounts (about 2 million at end-2025; KNF, 2026), where a brokerage account can hold listed ETFs. They complement PPK rather than replace it: employer (1.5% of salary) and state contributions make staying in PPK worthwhile, so this study compares portfolios, not accounts. **The client of this project is a first-time investor moving deposit savings into such an account.** Two reference points frame their decision: the deposit they hold now, and the PPK fund, the only investment many of them already own and the natural template to copy. Should they copy it, or can a data-driven allocation do better? Two features make the problem distinctive. First, Polish equities are volatile: 19.4% annualised in PLN over 2010–2026 (Table 1), against 11.8% for global equities. Second, the złoty weakens in global sell-offs, adding to crisis losses. Deep drawdowns, as in 2020 and 2022, are when new investors are most tempted to stop.

**Financial objective.** Construct a monthly-rebalanced, long-only portfolio in PLN for this investor that **maximises the net-of-cost Sharpe ratio and reduces the maximum drawdown relative to a PPK-style 70/30 fund**, the default the investor would otherwise copy. It must respect prudent retail diversification limits: equities ≤ 80% (the PPK ceiling, so the comparison is like-for-like), any single asset ≤ 60%, gold ≤ 20%. Success is defined *ex ante* with five criteria:

1. A higher net Sharpe ratio than the PPK-style benchmark.
2. A smaller maximum drawdown and 5% CVaR than that benchmark.
3. Incremental value over the *same* optimiser fed with naive historical-mean forecasts, isolating the contribution of AI.
4. Robustness across sub-periods, market regimes, trading costs and risk aversion.
5. Statistical significance under a bootstrap test.

Beating the deposit is necessary but uninformative over a decade of positive risk premia, so cash is reported but the PPK fund is the binding test.

**Why machine learning, and why not only simpler methods?** Expected returns are plausibly non-linear and state-dependent. Momentum behaves differently in high- and low-volatility markets, and the złoty's link to equities changes in stress. Tree ensembles and neural networks capture such interactions unaided (Gu, Kelly and Xiu, 2020). An unsupervised regime model adds an interpretable description of the market state (Ang and Bekaert, 2002). Against this, financial returns have a very low signal-to-noise ratio (Israel, Kelly and Moskowitz, 2020), and naive diversification is famously hard to beat out of sample (DeMiguel, Garlappi and Uppal, 2009). Every AI model is therefore benchmarked against classical alternatives (ridge, historical means, 1/N, risk parity, a trend rule).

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

- **Missing data and alignment.** Daily prices are restricted to business days. Holiday gaps are forward-filled for at most five days, and everything is sampled at month-end. The pipeline stops on any missing or implausible (>50%) monthly return instead of imputing silently.
- **Timing convention.** A feature dated *t* uses only information available at the close of month *t*. The target is the excess return of month *t*+1, and weights chosen at *t* earn month *t*+1 returns. Cash earns the WIBOR known at the start of the month.
- **Averaged yields.** OECD yields are monthly averages. Averaging creates spurious first-order autocorrelation in yield changes (Working, 1960), which would make bond returns look predictable. Every yield-based feature and the bond's own return history are **lagged one extra month**.
- **Non-stationarity.** Features are returns, changes, spreads, volatilities and drawdowns rather than price levels. The two level variables (VIX and the 10-year yield) are standardised inside each training window. Annual re-estimation on an expanding window lets the models adapt to structural change.
- **Leakage tests.** Automated tests (`tests/test_pipeline.py`) check that:
  - features dated *t* are identical when all data after *t* is deleted;
  - the target equals the next month's excess return;
  - cross-validation folds are ordered and purged;
  - the backtest applies weights to the following month.

### 2.3 Feature engineering

Each (month, asset) observation has 21 inputs, giving a panel of 739 observations:

- **Six asset-specific features:** 1-, 3- and 12-month momentum; 6- and 12-month volatility; drawdown from the 12-month high.
- **Eleven market-state features:** VIX level and change; Polish realised volatility; 1- and 3-month USD/PLN and 1-month EUR/PLN changes; the Polish 10-year yield and its change; the term spread (10Y − WIBOR) and Poland–US spread; the 3-month WIBOR change (policy cycle).
- **Three regime probabilities.**
- **Asset-identity dummies.**

Pooling the four assets quadruples the training data.

### 2.4 Models

**Unsupervised regimes.** A three-state Gaussian mixture (full covariance, 10 initialisations), a static, soft-clustering alternative to Hamilton's (1989) Markov-switching model, is fitted on five standardised stress variables: VIX, Polish equity volatility, the 3-month USD/PLN change, the change in the Polish yield and the term spread. States are ordered by mean VIX, so labels stay comparable across re-estimations. Their posterior probabilities enter the supervised models as features. Ex post, the profiles (Table 8) read as *Calm*, *Rising rates* (yields up, steep curve) and *Stress* (high VIX and Polish volatility, inverted curve).

**Supervised forecasts** of next-month excess returns:

- **HIST:** the expanding-window historical mean of each asset (naive benchmark).
- **RIDGE:** standardised linear regression with L2 shrinkage (classical benchmark).
- **RF:** a random forest of 300 trees, 50% feature subsampling, shallow depth.
- **GBM:** gradient-boosted trees with Huber loss, learning rate 0.02, subsample 0.7. The Huber loss is robust to crash months.
- **MLP:** a feed-forward neural network with L2 penalty and early stopping, averaged over five random seeds (its early-stopping validation set is drawn at random, not by date: a minor leakage risk). With about 200 monthly observations per asset, an LSTM would be over-parameterised.
- **ENS:** the equal-weight average of RF, GBM and MLP. **It was designated the main strategy before any out-of-sample result was examined.**

### 2.5 Validation and hyper-parameter tuning

At each re-estimation date *T* (every December from 2015 to 2025), models are trained on all observations whose targets are known by *T*. That is 215 to 695 observations. The models then forecast the following twelve months. Hyper-parameters are chosen inside each training window by an expanding **four-fold time-series cross-validation that splits on dates, not rows, purged and embargoed by one month** (López de Prado, 2018). The grids are:

- Ridge: α ∈ {1, 10, 100, 1000}
- RF: depth ∈ {2, 4} × minimum leaf ∈ {10, 30}
- GBM: depth ∈ {1, 2} × trees ∈ {100, 300}
- MLP: architecture ∈ {(8), (32, 16)} × L2 ∈ {0.1, 1}

Cross-validation consistently selects the most regularised settings (Annex), itself a sign that the signal is weak. Seeds are fixed throughout.

### 2.6 Portfolio construction

At each month-end the optimiser solves

  max_w  w′μ̂ − (γ/2) w′Σ̂w − τ‖w − w₋₁‖²

subject to: long-only weights; Σw ≤ 1, with the rest in cash; equities ≤ 80%; each asset ≤ 60%; gold ≤ 20%. Here μ̂ are the model forecasts and Σ̂ is the Ledoit–Wolf (2004) shrunk covariance of the last 60 months. The parameters are γ = 5 for risk aversion and τ = 0.05, a quadratic turnover penalty that damps noise-driven trading. All parameters were fixed before the backtest; γ and τ are varied only as robustness checks. Transaction costs of **25 bp per unit of one-way turnover** are charged on trades measured against drifted weights. That is a realistic level for Polish retail brokerage fees plus ETF spreads.

### 2.7 Benchmarks and metrics

The benchmarks are:

- **PPK 70/30:** 40% Polish equities, 30% global equities, 30% Polish bonds. This stylises a long-dated PPK fund.
- **60/40**
- **Equal weight (1/N)** across the four risky assets
- **Risk parity:** inverse 12-month volatility
- **Trend-filtered PPK:** time-series momentum (Moskowitz, Ooi and Pedersen, 2012); an asset is held only if its 12-month return beats cash.
- **Cash**
- **MV-Historical:** the identical optimiser fed with historical means.

Financial metrics are CAGR, volatility, Sharpe and Sortino ratios (excess over WIBOR), maximum drawdown, Calmar ratio, monthly 5% CVaR, turnover and cost drag. Sharpe differences are tested with a paired, centred stationary bootstrap (Politis and Romano, 1994; 5,000 resamples, mean block length 6 months). Forecast accuracy is measured with the out-of-sample R² against the historical mean (Campbell and Thompson, 2008) and tested with Diebold–Mariano statistics (Newey–West variance, Harvey–Leybourne–Newbold correction). Deflated Sharpe ratios (Bailey and López de Prado, 2014) correct for the thirteen strategies tried.

## 3. Empirical Results

### 3.1 Forecast accuracy

*Table 2 - Out-of-sample R² vs. historical mean (%), Jan 2016 – Oct 2026 (`table2_oos_r2.md`)*

| Model | All assets | Polish eq. | Global eq. | PL bonds | Gold |
|:--|--:|--:|--:|--:|--:|
| RIDGE | 0.44 | 0.89 | 1.24 | −2.68 | −0.14 |
| RF | 0.18 | **2.33** | −1.60 | −7.03 | −0.77 |
| GBM | 0.05 | 1.91 | −1.78 | −3.01 | −1.35 |
| MLP | −1.27 | −0.73 | −1.95 | −9.56 | 0.18 |
| ENS | 0.33 | 1.59 | −0.89 | −4.73 | 0.08 |

Predictability is small and uneven. Pooled R² values of 0.0–0.4% match the monthly values in Gu, Kelly and Xiu (2020). The tree models do find signal in **Polish equities** (R² of 1.6–2.3%, hit rate 58–62%), consistent with a less efficient emerging market. Every model loses to the historical mean on **Polish bonds**, where the 2022 inflation shock broke a decade of falling yields.

*Table 2c - Diebold–Mariano tests vs historical mean, pooled (`table2c_diebold_mariano.md`)*

| | RIDGE | RF | GBM | MLP | ENS |
|:--|--:|--:|--:|--:|--:|
| DM statistic | 0.45 | 0.14 | 0.03 | −0.58 | 0.23 |
| p-value | 0.33 | 0.44 | 0.49 | 0.72 | 0.41 |

No model is significantly more accurate than the historical mean; for bonds the random forest is nearly significantly worse (DM = −1.97). Hit rates of about 55% barely beat the naive 54%, so weak forecasts can add value only through sizing and risk control.

### 3.2 Portfolio performance

*Table 3 - Net-of-cost performance, Jan 2016 – Oct 2026, 130 months (`table3_performance_net.md`)*

| Strategy | CAGR % | Vol % | Sharpe | Sortino | Max DD % | CVaR 5% | Turnover/yr |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **AI-Ensemble (main)** | 7.47 | 6.39 | 0.66 | 1.07 | −17.37 | −3.58 | 0.83 |
| AI-Ensemble (PPK risk)† | **10.63** | 7.69 | **0.94** | 1.71 | −13.23 | −3.73 | 0.80 |
| MV-Historical (PPK risk)† | 9.14 | 8.06 | 0.73 | 1.23 | −15.08 | −3.90 | 0.31 |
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
| Cash (WIBOR) | 3.25 | 0.67 | – | – | 0.00 | 0.02 | 0.00 |

† Variant with ex-ante volatility capped at the PPK fund's, added after the main results (Section 3.3).

![Figure 1 - Cumulative net wealth of PLN 100](../results/figures/fig1_cumulative_wealth.png)

![Figure 2 - Drawdowns](../results/figures/fig2_drawdowns.png)

Against the PPK-style fund, the AI-Ensemble meets success criteria 1 and 2: a higher Sharpe ratio (0.66 vs 0.60), 38% lower volatility, a drawdown 7.4 points smaller and a monthly CVaR 2.5 points lower (Figure 2). The price is a 1.7-point lower CAGR (PLN 218 vs 259 per PLN 100; Figure 1), because the optimiser held only 28% in equities on average (Figure 3). The MLP dominates the PPK fund on every metric, but selecting it after the fact would be data snooping.

Criterion 3 is **not** met in this setting. The identical optimiser with historical means reaches a Sharpe ratio of 0.73 and naive 1/N 0.86, the best pre-specified strategy, echoing DeMiguel, Garlappi and Uppal (2009). Diversifying away from the home-biased 70/30 mix accounts for the whole improvement: MV-Historical holds almost no Polish equities (0.5% on average) and 58% in global equities.

![Figure 3 - AI-Ensemble allocation through time](../results/figures/fig3_weights_ai_ensemble.png)

*Table 11 - 500 zł paid in each month, January 2016 – October 2026; today's money uses the Polish HICP (Eurostat, 2026b), up 61% (`table11_savings_real.md`)*

| | Deposit (after tax) | PPK 70/30 | 1/N | AI-Ensemble | AI-Ens. (PPK risk)† |
|:--|--:|--:|--:|--:|--:|
| Final value (zł) | 78,103 | 121,503 | 125,222 | 106,083 | 133,594 |
| Real gain, today's zł | −9,040 | 34,360 | 38,079 | 18,940 | 46,451 |

For a saver, the decision to invest at all dominates: 500 zł a month in a deposit lost 9,040 zł of purchasing power, while every portfolio gained (Table 11).

### 3.3 Statistical significance

*Table 4 - Bootstrap tests of Sharpe-ratio differences (`table4_sharpe_tests.md`)*

| Comparison | ΔSharpe | 90% CI | p (one-sided) |
|:--|--:|:--:|--:|
| AI-Ensemble vs PPK 70/30 | +0.07 | [−0.30, 0.51] | 0.42 |
| AI-Ensemble vs MV-Historical | −0.07 | [−0.35, 0.26] | 0.69 |
| AI-Ensemble vs 1/N | −0.20 | [−0.49, 0.13] | 0.89 |
| AI-MLP vs PPK 70/30 | +0.21 | [−0.11, 0.51] | 0.14 |
| MV-Historical vs PPK 70/30 | +0.14 | [−0.29, 0.55] | 0.31 |
| AI-Ens. (PPK risk)† vs PPK 70/30 | +0.35 | [0.03, 0.69] | 0.049 |
| AI-Ens. (PPK risk)† vs MV-Hist. (PPK risk)† | +0.21 | [−0.02, 0.48] | 0.09 |
| AI-Ens. (PPK risk)† vs 1/N | +0.08 | [−0.16, 0.33] | 0.32 |

With 130 months, no pre-specified Sharpe difference is significant, so criterion 5 fails: a Sharpe gap of 0.2 cannot be distinguished from luck.

*Table 4b - Deflated Sharpe ratios, 13 strategies tried (`table4b_deflated_sharpe.md`)*

| | AI-Ensemble | AI-Ens. (PPK risk) | AI-MLP | MV-Historical | 1/N | PPK 70/30 |
|:--|--:|--:|--:|--:|--:|--:|
| Sharpe | 0.66 | 0.94 | 0.80 | 0.73 | 0.86 | 0.60 |
| DSR | 0.93 | 0.99 | 0.97 | 0.96 | 0.98 | 0.88 |

The deflated Sharpe ratio is the probability that the true Sharpe ratio beats the best of thirteen skill-less strategies (luck hurdle 0.22 annualised). The pre-specified AI-Ensemble falls short of 95%; the MLP passes, but so do 1/N and MV-Historical, and even PPK scores 0.88: the decade's risk premia, not AI skill.

**A risk-budget variant (added after the main results).** With γ = 5 the optimiser takes far less risk than the PPK fund (28% equities), so a saver comparing growth sees a loss. A natural product design instead caps the AI's risk at the PPK fund's: each month it maximises the forecast return subject to an ex-ante volatility no higher than the PPK portfolio's. The cap is a ceiling, not a target: it binds in only 5% of months, because the turnover penalty slows trading (ex-ante volatility 7.7% against 9.8%; Table 7b). The variant earns 10.6% a year against 9.2%, with a −13.2% drawdown (Sharpe 0.94), and beats the same rule fed with historical means (9.1%; Table 4). It wins in three of four sub-periods, survives 100 bp costs (Sharpe 0.86) and has the highest deflated Sharpe ratio (0.99). Designed after seeing the results, it is reported as a variant, not as the main strategy.

### 3.4 Robustness

**Sub-periods (Table 5).** The AI-Ensemble beats the PPK fund's Sharpe ratio in three of four periods:

| Period | AI-Ensemble Sharpe | PPK Sharpe |
|:--|--:|--:|
| 2016–19 | 1.23 | 0.77 |
| 2020–21 | 0.90 | 0.56 |
| 2022 | −0.96 | −1.18 |
| 2023–26 | 1.37 | 1.72 (PPK wins in the equity rally) |

Its drawdown is smaller in every period, most in the crises: −5.3% vs −15.0% in COVID and −13.4% vs −20.6% in 2022.

**Transaction costs (Table 6, Figure 6).** The AI strategies trade about three times as much as the static mixes. At 100 bp the AI-Ensemble's Sharpe ratio (0.56) falls below the PPK fund's (0.58); its advantage holds only below roughly 80 bp.

![Figure 6 - Cost sensitivity](../results/figures/fig6_cost_sensitivity.png)

**Risk aversion and turnover penalty (Table 7).** With γ = 2 the AI-Ensemble reaches a Sharpe ratio of 0.78, beating MV-Historical (0.73); with γ = 10 it falls to 0.50. Without a turnover penalty (τ = 0) it drops to 0.49 while MV-Historical rises to 0.80: noisy ML forecasts need the penalty, stable historical means do not.

*Table 7b - Risk-capped variant vs turnover penalty τ (`table7b_risk_budget_tau.md`)*

| τ | 0 | 0.02 | 0.05 | 0.1 | 0.2 |
|:--|--:|--:|--:|--:|--:|
| Sharpe | 0.63 | 0.94 | 0.94 | 0.75 | 0.71 |
| CAGR % | 8.57 | 11.50 | 10.63 | 8.68 | 8.10 |
| Max DD % | −18.5 | −14.9 | −13.2 | −15.3 | −14.1 |
| Cap binds, % of months | 37 | 18 | 5 | 0 | 0 |

The same holds for the variant (Table 7b): it beats the PPK fund (0.60) at every τ, but 1/N (0.86) only for τ between 0.02 and 0.05. Its advantage over 1/N is therefore fragile.

### 3.5 Regimes and interpretability

![Figure 4 - Out-of-sample regimes](../results/figures/fig4_regimes.png)

*Table 8 - Regime profiles, out-of-sample decision months (`table8_regime_profile.md`)*

| Regime | Months | VIX | Δ PL 10Y (pp) | Term spread | Next-month PL equity % | Next-month PL bonds % |
|:--|--:|--:|--:|--:|--:|--:|
| Calm | 71 | 18.4 | −0.06 | 0.52 | 0.83 | 0.70 |
| Rising rates | 52 | 17.7 | +0.15 | 1.20 | 1.05 | −0.23 |
| Stress | 8 | 23.4 | −0.02 | −0.33 | 3.22 | −1.84 |

The regimes are economically interpretable, as in Kritzman, Page and Turkington (2012). *Rising rates* months are followed by negative bond returns. *Stress* months are rare (eight, including March and September 2022, with an inverted Polish curve; Figure 4) and are followed by poor bond and gold returns but strong Polish equity rebounds. The model fitted on 2010–2019 labelled March 2020 as *Calm*: a Gaussian mixture assigns points far outside its training data to its widest component, so an unprecedented shock can be misread.

Permutation importance on out-of-sample data (Table 10, Figure 5) shows what drives the ensemble's forecasts:

- **The VIX** (0.66% MSE increase when permuted) and **the 1-month USD/PLN change** (0.59%) matter most: global risk appetite and the złoty drive a PLN investor's returns.
- Regime probabilities add little once VIX is included (0.03%).
- Polish realised volatility *hurts* out of sample (−0.89%), a sign of residual overfitting.

![Figure 5 - Permutation importance](../results/figures/fig5_feature_importance.png)

### 3.6 Error analysis

The ensemble's main failure is 2022: trained on a decade of falling yields, it held on average **56% in bonds through 2022**, while the Polish 10-year yield rose from 3.3% (December 2021) to 7.8% (October 2022). After *Stress* months it de-risked and earned −7.4% annualised excess return, while the PPK fund earned +6.6% by staying invested through the rebound (Table 9). Eight stress months and one inflation episode are too few to learn from. The risk-budget variant, which stays more invested, avoids both errors (34% in bonds during 2022; +8.7% after stress).

## 4. Conclusion and Implementation Risks

For a Polish saver moving deposits into IKE/IKZE, three results are robust and one is not. Investing at all matters most: a deposit lost purchasing power while every portfolio gained. **Diversifying away from the PPK home bias** raised the Sharpe ratio and cut the worst drawdown from −25% to −13% to −15% (1/N, MV-Historical, the variant). AI return forecasts are weak on their own. What is **not** robust is AI's value on top of diversification: none in the pre-specified setting, and in the risk-capped variant, designed after the main results, 0.6 points a year more than 1/N at similar realised risk (p = 0.32), and only for τ of 0.02–0.05. The recommendation is therefore to keep PPK and invest further savings in a diversified portfolio at no more than PPK's risk, with AI as a layer whose extra return needs confirmation on new data. The dashboard turns this into a monthly plan in złoty, showing the cost of staying in a deposit, the IKE/IKZE tax benefit, the 1/N alternative and how deep a bad year would have been.

**Implementation risks.**

- **Overfitting and model selection.** The best performer (MLP) was not the pre-specified one. Picking it, or the risk-budget variant, now would overstate expected performance (Table 4b). Cross-validation already pushed every model towards maximal regularisation.
- **Data limitations.**
  - The bond index is synthetic and built from averaged yields, so it understates bond volatility. That may explain the optimiser's large bond weights.
  - The ETFs are US-listed proxies, which EU retail investors cannot buy (PRIIPs); UCITS equivalents and a real bond fund would add tracking differences.
  - No ETF tracks the long-dated Polish bond index; inflation-linked retail savings bonds (EDO), eligible for IKE, are the practical substitute and a missing benchmark.
  - The sample has only about one decade out of sample and few stress episodes.
- **Horizon.** Results target savers far from retirement; unlike target-date PPK funds, the strategy has no age-based glide path.
- **Structural breaks.** Inflation regimes, NBP policy shifts and geopolitical shocks (2022) are outside the training distribution.
- **Computational cost.** Trivial: the full study re-estimates in about two minutes on a laptop.
- **Regulation and scope.** PPK funds could not adopt the tool, since the law fixes their equity share and domestic bias. Personalised advice would require MiFID II suitability assessments and model-risk governance; ESMA (2024) keeps firms responsible for AI-supported decisions. Regime labels and feature importances aid explainability.

Future work: forecasting volatility rather than returns (Moreira and Muir, 2017), EDO bonds as an asset, and testing the variant on post-2026 data.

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
- **A3. Sub-period drawdowns, cost and risk-aversion sensitivity, regime-conditional returns:** Tables 5b, 6, 7 and 9 in `results/tables/`.
- **A4. MV-Historical allocation through time:** `results/figures/fig3b_weights_mv_hist.png`.
