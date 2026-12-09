"""Reproduce every number, table and figure in the manuscript.

Usage
-----
    python run_all.py            # uses the cached raw data in data/raw (exact reproduction)
    python run_all.py --refresh  # re-downloads Yahoo Finance, FRED and Eurostat data first

Runtime: about 5 minutes on a laptop (8 cores), including the external validation.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ppk import config as C  # noqa: E402
from ppk import data, external, features, metrics, models, portfolio, report  # noqa: E402

STRATEGY_NAMES = {"HIST": "MV-Historical", "RIDGE": "AI-Ridge", "RF": "AI-RandomForest",
                  "GBM": "AI-GradientBoosting", "MLP": "AI-MLP", "ENS": "AI-Ensemble"}
MAIN = "AI-Ensemble"   # pre-specified main strategy (chosen before seeing out-of-sample results)
RB_MAIN = "AI-Ensemble (PPK risk)"   # risk-budget variant, added after the main results
SUBPERIODS = {
    "2016-2019 (pre-COVID)": ("2016-01-31", "2019-12-31"),
    "2020-2021 (COVID & recovery)": ("2020-01-31", "2021-12-31"),
    "2022 (inflation & war)": ("2022-01-31", "2022-12-31"),
    "2023-2026 (disinflation)": ("2023-01-31", "2026-12-31"),
}


def main(refresh: bool = False) -> None:
    t0 = time.time()
    np.random.seed(C.SEED)
    for p in (C.FIGURES, C.TABLES, C.DATA_PROC, C.RESULTS / "app"):
        p.mkdir(parents=True, exist_ok=True)

    print("[1/7] Data")
    d = data.build_monthly(refresh=refresh)
    R, cash = d["returns"], d["cash"]
    excess = R.sub(cash, axis=0)
    report.save_table(data.summary_table(d), "table1_data_summary")
    pd.concat([R, cash], axis=1).to_csv(C.DATA_PROC / "monthly_returns_pln.csv")

    print("[2/7] Features and walk-forward estimation")
    panel, state = features.build_panel(d)
    panel.to_csv(C.DATA_PROC / "feature_panel.csv")
    wf = models.walk_forward(panel, state)
    fc, regimes = wf["forecasts"], wf["regimes"]
    fm = models.forecast_metrics(fc, wf["targets"])
    report.save_table(fm.pivot(index="Model", columns="Scope", values="R2_oos (%)")
                      .loc[models.ALL_FORECASTS], "table2_oos_r2")
    report.save_table(fm[fm["Scope"] == "All assets"].set_index("Model").drop(columns="Scope"),
                      "table2b_forecast_accuracy_pooled")
    report.save_table(models.diebold_mariano_table(fc, wf["targets"]), "table2c_diebold_mariano")
    report.save_table(wf["params"].set_index(["refit", "model"]).fillna(""), "annex_hyperparameters")

    print("[3/7] Portfolios and benchmarks")
    weights = {}
    for m, name in STRATEGY_NAMES.items():
        mu = fc[m].unstack("asset")[C.ASSETS]
        weights[name] = portfolio.optimised_weights(mu, excess)
    dates = weights[MAIN].index
    weights.update(portfolio.benchmark_weights(dates, R, cash))
    # Risk-budget variant: ex-ante risk capped at the PPK-style fund's (post hoc, see manuscript 3.3)
    for m, name in [("ENS", RB_MAIN), ("HIST", "MV-Historical (PPK risk)")]:
        weights[name] = portfolio.risk_budget_weights(fc[m].unstack("asset")[C.ASSETS], excess)
    # Classical time-series benchmarks: AR(1) return forecasts under the same risk cap, and an
    # EWMA (RiskMetrics) volatility-managed PPK fund that forecasts risk instead of returns.
    weights["AR(1) (PPK risk)"] = portfolio.risk_budget_weights(fc["AR"].unstack("asset")[C.ASSETS], excess)
    weights["Vol-managed PPK (EWMA)"] = portfolio.vol_managed_weights(dates, excess)
    bts = {k: portfolio.backtest(w, R, cash) for k, w in weights.items()}

    order = [MAIN, RB_MAIN, "MV-Historical (PPK risk)", "AR(1) (PPK risk)", "AI-MLP", "AI-GradientBoosting", "AI-RandomForest", "AI-Ridge", "MV-Historical",
             "PPK 70/30", "60/40", "Equal weight (1/N)", "Risk parity", "Trend-filtered PPK", "Vol-managed PPK (EWMA)", "Cash (WIBOR)"]
    perf = metrics.performance_table(bts).loc[order]
    report.save_table(perf, "table3_performance_net")
    report.save_table(metrics.performance_table(bts, "gross").loc[order], "table3b_performance_gross")

    print("[4/7] Statistical tests and robustness")
    tests = {}
    for a, b in [(MAIN, "PPK 70/30"), (MAIN, "60/40"), (MAIN, "MV-Historical"), (MAIN, "Equal weight (1/N)"),
                 ("AI-MLP", "PPK 70/30"), ("AI-MLP", "MV-Historical"), ("MV-Historical", "PPK 70/30"),
                 (RB_MAIN, "PPK 70/30"), (RB_MAIN, "MV-Historical (PPK risk)"), (RB_MAIN, "Equal weight (1/N)"),
                 (RB_MAIN, "AR(1) (PPK risk)"), ("Vol-managed PPK (EWMA)", "PPK 70/30")]:
        tests[f"{a} vs {b}"] = metrics.sharpe_diff_test(bts[a], bts[b])
    report.save_table(pd.DataFrame(tests).T, "table4_sharpe_tests", ".3f")
    trials = [k for k in order if k != "Cash (WIBOR)"]   # every strategy tried counts as a trial
    report.save_table(metrics.deflated_sharpe_table(bts, trials), "table4b_deflated_sharpe", ".3f")

    key = [MAIN, RB_MAIN, "AI-MLP", "MV-Historical", "PPK 70/30", "60/40", "Equal weight (1/N)"]
    rows = []
    for label, (s, e) in SUBPERIODS.items():
        for k in key:
            sub = bts[k].loc[s:e]
            p = metrics.performance(sub)
            rows.append({"Period": label, "Strategy": k, "Return (ann., %)": sub["net"].mean() * 1200,
                         "Sharpe": p["Sharpe"], "Max DD (%)": p["Max DD (%)"]})
    sub_tab = pd.DataFrame(rows)
    report.save_table(sub_tab.pivot(index="Strategy", columns="Period", values="Sharpe").loc[key],
                      "table5_subperiod_sharpe")
    report.save_table(sub_tab.pivot(index="Strategy", columns="Period", values="Max DD (%)").loc[key],
                      "table5b_subperiod_maxdd")

    cost_tab = pd.DataFrame({
        k: {c: metrics.sharpe(portfolio.backtest(weights[k], R, cash, c)["net"], bts[k]["cash"])
            for c in C.COST_GRID_BPS} for k in [MAIN, RB_MAIN, "AI-MLP", "MV-Historical", "PPK 70/30", "Equal weight (1/N)"]
    })
    cost_tab.index.name = "Cost (bp)"
    report.save_table(cost_tab, "table6_cost_sensitivity")

    ra_rows = {}
    for g in C.RISK_AVERSION_GRID:
        for m in ["ENS", "HIST"]:
            w = portfolio.optimised_weights(fc[m].unstack("asset")[C.ASSETS], excess, gamma=g)
            p = metrics.performance(portfolio.backtest(w, R, cash))
            ra_rows[(f"gamma = {g:g}", STRATEGY_NAMES[m])] = {
                "CAGR (%)": p["CAGR (%)"], "Vol (%)": p["Vol (%)"], "Sharpe": p["Sharpe"],
                "Max DD (%)": p["Max DD (%)"], "Avg equity (%)": 100 * w[C.EQUITY_ASSETS].sum(axis=1).mean()}
    for tau in [0.0, 0.2]:
        for m in ["ENS", "HIST"]:
            w = portfolio.optimised_weights(fc[m].unstack("asset")[C.ASSETS], excess, tau=tau)
            p = metrics.performance(portfolio.backtest(w, R, cash))
            ra_rows[(f"tau = {tau:g}", STRATEGY_NAMES[m])] = {
                "CAGR (%)": p["CAGR (%)"], "Vol (%)": p["Vol (%)"], "Sharpe": p["Sharpe"],
                "Max DD (%)": p["Max DD (%)"], "Avg equity (%)": 100 * w[C.EQUITY_ASSETS].sum(axis=1).mean()}
    report.save_table(pd.DataFrame(ra_rows).T, "table7_risk_aversion_sensitivity")

    # Risk-budget variant: how often the PPK risk cap binds, and sensitivity to the turnover penalty
    rb_rows = {}
    for tau in C.RISK_BUDGET_TAU_GRID:
        for m in ["ENS", "HIST"]:
            w = portfolio.risk_budget_weights(fc[m].unstack("asset")[C.ASSETS], excess, tau=tau)
            p = metrics.performance(portfolio.backtest(w, R, cash))
            v = portfolio.ex_ante_vol(w, excess)
            rb_rows[(f"tau = {tau:g}", f"{STRATEGY_NAMES[m]} (PPK risk)")] = {
                "CAGR (%)": p["CAGR (%)"], "Vol (%)": p["Vol (%)"], "Sharpe": p["Sharpe"],
                "Max DD (%)": p["Max DD (%)"],
                "Ex-ante vol (%)": 100 * v["portfolio"].mean(), "PPK ex-ante vol (%)": 100 * v["benchmark"].mean(),
                "Cap binds (% of months)": 100 * (v["portfolio"] >= 0.99 * v["benchmark"]).mean()}
    report.save_table(pd.DataFrame(rb_rows).T, "table7b_risk_budget_tau")

    # Saver illustration: 500 zł a month, nominal and in today's money (Eurostat HICP)
    hicp = data.load_hicp(refresh)
    dates_bt = bts[MAIN].index
    paid = C.MONTHLY_SAVING * len(dates_bt)
    paid_real = metrics.paid_in_today_money(dates_bt, C.MONTHLY_SAVING, hicp)
    sav_series = {"Bank deposit (WIBOR 3M after 19% tax)": bts[MAIN]["cash"] * (1 - C.BELKA_TAX)}
    for k in ["PPK 70/30", "Equal weight (1/N)", MAIN, RB_MAIN]:
        sav_series[k] = bts[k]["net"]
    sav = {k: {"Final value (zl)": metrics.savings_value(r, C.MONTHLY_SAVING), "Paid in (zl)": paid,
               "Paid in, today's zl": paid_real} for k, r in sav_series.items()}
    sav = pd.DataFrame(sav).T
    sav["Real gain, today's zl"] = sav["Final value (zl)"] - sav["Paid in, today's zl"]
    report.save_table(sav, "table11_savings_real", ".0f")

    # Regimes: profile and regime-conditional performance
    names = ["Calm", "Rising rates", "Stress"] if C.N_REGIMES == 3 else [f"Regime {k}" for k in range(C.N_REGIMES)]
    reg_lab = regimes.values.argmax(axis=1)
    reg_ser = pd.Series(np.array(names)[reg_lab], index=regimes.index)
    prof = state.loc[regimes.index, ["vix", "rv_pleq_1m", "usdpln_3m", "d_pl10y", "term_spread"]].copy()
    prof["regime"] = reg_ser
    nxt = R.shift(-1).loc[regimes.index].mul(100)
    nxt.columns = [f"next-month {C.ASSET_LABELS[c]} (%)" for c in nxt.columns]
    prof = prof.join(nxt)
    profile = prof.groupby("regime").mean().reindex(names)
    profile.insert(0, "Months", prof.groupby("regime").size().reindex(names))
    report.save_table(profile, "table8_regime_profile")

    held_regime = reg_ser.copy()
    held_regime.index = held_regime.index + pd.offsets.MonthEnd(1)
    rc = {k: (bts[k]["net"] - bts[k]["cash"]).groupby(held_regime).mean().reindex(names) * 1200 for k in key}
    report.save_table(pd.DataFrame(rc).T, "table9_regime_conditional_excess_return")

    print("[5/7] Interpretability and figures")
    imp = models.permutation_importance_oos(wf["fits"])
    report.save_table(imp, "table10_permutation_importance", ".3f")
    plot_keys = [MAIN, RB_MAIN, "MV-Historical", "PPK 70/30", "Equal weight (1/N)"]
    report.fig_cumulative(bts, plot_keys)
    report.fig_drawdowns(bts, [MAIN, RB_MAIN, "PPK 70/30", "Equal weight (1/N)"])
    report.fig_weights(weights[MAIN], "AI-Ensemble allocation through time", "fig3_weights_ai_ensemble.png")
    report.fig_weights(weights["MV-Historical"], "MV-Historical allocation through time", "fig3b_weights_mv_hist.png")
    report.fig_regimes(regimes, state, names)
    report.fig_importance(imp)
    report.fig_cost_sensitivity(cost_tab[[MAIN, "MV-Historical", "PPK 70/30", "Equal weight (1/N)"]])

    print("[6/7] External validation: the frozen pipeline in Germany and Italy (pre-specified)")
    ext_perf, ext_tests = external.run_all_markets()
    report.save_table(ext_perf, "table12_external_validation")
    report.save_table(ext_tests, "table12b_external_tests", ".3f")

    print("[7/7] Exporting data for the Streamlit app")
    app = C.RESULTS / "app"
    R.to_csv(app / "returns.csv")
    cash.to_csv(app / "cash.csv")
    fc.to_csv(app / "forecasts.csv")
    regimes.set_axis(names, axis=1).to_csv(app / "regimes.csv")
    state.to_csv(app / "state.csv")
    pd.concat({k: w for k, w in weights.items()}, names=["strategy", "date"]).to_csv(app / "weights.csv")
    hicp.to_csv(app / "hicp.csv")

    print(f"Done in {time.time() - t0:.0f}s. Main results:")
    print(perf[["CAGR (%)", "Vol (%)", "Sharpe", "Max DD (%)", "Turnover (ann.)"]].round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="re-download raw data")
    main(ap.parse_args().refresh)
