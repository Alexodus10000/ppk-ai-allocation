"""Check that the numbers quoted in paper/manuscript.md match the tables written by run_all.py.

    python check_manuscript.py        # after python run_all.py; exit code 1 on any mismatch

Every check formats a value from results/tables (or results/app) the way the manuscript prints it and
verifies that the resulting text appears in the manuscript. Table rows are checked cell by cell; key
numbers in the text are checked in their sentence context. It also checks the word limits of the
course guidelines (abstract <= 250 words, body 2,000-3,000 words excluding tables and captions).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results" / "tables"
PAPER = ROOT / "paper" / "manuscript.md"
MULTI_INDEX = {"table7_risk_aversion_sensitivity": 2, "table7b_risk_budget_tau": 2,
               "table12_external_validation": 2, "table12b_external_tests": 2}
_cache: dict[str, pd.DataFrame] = {}


def tab(name: str) -> pd.DataFrame:
    if name not in _cache:
        n = MULTI_INDEX.get(name, 1)
        _cache[name] = pd.read_csv(TABLES / f"{name}.csv", index_col=list(range(n)))
    return _cache[name]


def v(name: str, row, col) -> float:
    return float(tab(name).loc[row, col])


def fmt(x: float, spec: str = ".2f") -> str:
    """Format like the manuscript: Unicode minus, thousands separators where the spec asks."""
    s = format(x, spec)
    if re.fullmatch(r"[-+]?0(\.0+)?", s.lstrip("+-")) and s.startswith("-"):
        s = s[1:]   # no "−0.00"
    return s.replace("-", "−")


def row(label: str, values: list[str]) -> str:
    return "| " + label + " | " + " | ".join(values) + " |"


def checks() -> list[tuple[str, str]]:
    """(description, text that must appear in the manuscript, with ** bold markers removed)."""
    out = []
    add = lambda desc, text: out.append((desc, text))
    t3 = "table3_performance_net"
    perf_cols = [("CAGR (%)", ".2f"), ("Vol (%)", ".2f"), ("Sharpe", ".2f"), ("Sortino", ".2f"),
                 ("Max DD (%)", ".2f"), ("CVaR 5% (m, %)", ".2f"), ("Turnover (ann.)", ".2f")]

    # ---- Table 1: data summary
    for r in ["Polish equities", "Global equities (PLN)", "Polish gov. bonds", "Gold (PLN)", "Cash (WIBOR 3M)"]:
        add(f"Table 1 {r}", row(r, [fmt(v("table1_data_summary", r, c)) for c in
                                    ["Mean (ann., %)", "Vol (ann., %)", "Min month (%)", "Max month (%)", "Skew"]]))

    # ---- Table 2: out-of-sample R2; Table 3: Diebold-Mariano
    r2_cols = ["All assets", "Polish equities", "Global equities (PLN)", "Polish gov. bonds", "Gold (PLN)"]
    for m, label in [("AR", "AR(1)"), ("RIDGE", "RIDGE"), ("RF", "RF"), ("GBM", "GBM"), ("MLP", "MLP"), ("ENS", "ENS")]:
        add(f"Table 2 {m}", row(label, [fmt(v("table2_oos_r2", m, c)) for c in r2_cols]))
    dm_models = ["AR", "RIDGE", "RF", "GBM", "MLP", "ENS"]
    add("Table 3 DM", row("DM statistic", [fmt(v("table2c_diebold_mariano", m, "DM (all assets)")) for m in dm_models]))
    add("Table 3 p", row("p-value", [fmt(v("table2c_diebold_mariano", m, "p-value (all)")) for m in dm_models]))
    min_p = min(v("table2c_diebold_mariano", m, "p-value (all)") for m in dm_models if m != "AR")
    add("Abstract DM", f"Diebold–Mariano p ≥ {fmt(min_p)}")

    # ---- Table 4: net performance
    names = {"AI-Ensemble": "AI-Ensemble (main)", "AI-Ensemble (PPK risk)": "AI-Ensemble (PPK risk)†",
             "MV-Historical (PPK risk)": "MV-Historical (PPK risk)†", "AR(1) (PPK risk)": "AR(1) (PPK risk)†"}
    for r in tab(t3).index:
        if r == "Cash (WIBOR)":
            continue
        add(f"Table 4 {r}", row(names.get(r, r), [fmt(v(t3, r, c), f) for c, f in perf_cols]))

    # ---- Table 5: savings in today's money
    sav = "table11_savings_real"
    order = ["Bank deposit (WIBOR 3M after 19% tax)", "PPK 70/30", "Equal weight (1/N)", "AI-Ensemble", "AI-Ensemble (PPK risk)"]
    add("Table 5 final", row("Final value (zł)", [fmt(v(sav, r, "Final value (zl)"), ",.0f") for r in order]))
    add("Table 5 real", row("Real gain, today's zł", [fmt(v(sav, r, "Real gain, today's zl"), ",.0f") for r in order]))
    add("Text deposit real loss", f"lost {fmt(-v(sav, order[0], 'Real gain, today' + chr(39) + 's zl'), ',.0f')} zł of purchasing power")

    # ---- Table 6: bootstrap tests
    t4 = "table4_sharpe_tests"
    tests = [("AI-Ensemble vs PPK 70/30", "AI-Ensemble vs PPK 70/30", ".2f"),
             ("AI-Ensemble vs MV-Historical", "AI-Ensemble vs MV-Historical", ".2f"),
             ("AI-Ensemble vs Equal weight (1/N)", "AI-Ensemble vs 1/N", ".2f"),
             ("AI-MLP vs PPK 70/30", "AI-MLP vs PPK 70/30", ".2f"),
             ("MV-Historical vs PPK 70/30", "MV-Historical vs PPK 70/30", ".2f"),
             ("AI-Ensemble (PPK risk) vs PPK 70/30", "AI-Ens. (PPK risk)† vs PPK 70/30", ".3f"),
             ("AI-Ensemble (PPK risk) vs MV-Historical (PPK risk)", "AI-Ens. (PPK risk)† vs MV-Hist. (PPK risk)†", ".2f"),
             ("AI-Ensemble (PPK risk) vs Equal weight (1/N)", "AI-Ens. (PPK risk)† vs 1/N", ".2f"),
             ("AI-Ensemble (PPK risk) vs AR(1) (PPK risk)", "AI-Ens. (PPK risk)† vs AR(1) (PPK risk)†", ".2f"),
             ("Vol-managed PPK (EWMA) vs PPK 70/30", "Vol-managed PPK vs PPK 70/30", ".2f")]
    for key, label, pf in tests:
        add(f"Table 6 {key}", row(label, [fmt(v(t4, key, "Sharpe diff"), "+.2f"),
                                          f"[{fmt(v(t4, key, '90% CI low'))}, {fmt(v(t4, key, '90% CI high'))}]",
                                          fmt(v(t4, key, "p-value (one-sided)"), pf)]))

    # ---- Table 7: deflated Sharpe
    dsr = "table4b_deflated_sharpe"
    keys = ["AI-Ensemble", "AI-Ensemble (PPK risk)", "AI-MLP", "MV-Historical", "Equal weight (1/N)", "PPK 70/30"]
    add("Table 7 Sharpe", row("Sharpe", [fmt(v(dsr, k, "Sharpe (ann.)")) for k in keys]))
    add("Table 7 DSR", row("DSR", [fmt(v(dsr, k, "DSR")) for k in keys]))
    add("Text DSR trials", f"*Table 7 - Deflated Sharpe ratios, {len(tab(dsr))} strategies tried")
    add("Text luck hurdle", f"(luck hurdle {fmt(v(dsr, 'PPK 70/30', 'Luck hurdle (ann.)'))})")

    # ---- Table 8: sub-periods
    sp = "table5_subperiod_sharpe"
    labels = ["2016–19", "2020–21", "2022"]
    for c, lab in zip(tab(sp).columns[:3], labels):
        add(f"Table 8 {lab}", row(lab, [fmt(v(sp, "AI-Ensemble", c)), fmt(v(sp, "PPK 70/30", c))]))
    dd = "table5b_subperiod_maxdd"
    covid, war = tab(dd).columns[1], tab(dd).columns[2]
    add("Text sub-period drawdowns",
        f"{fmt(v(dd, 'AI-Ensemble', covid), '.1f')}% vs {fmt(v(dd, 'PPK 70/30', covid), '.1f')}% in COVID and "
        f"{fmt(v(dd, 'AI-Ensemble', war), '.1f')}% vs {fmt(v(dd, 'PPK 70/30', war), '.1f')}% in 2022")

    # ---- Table 9: turnover penalty of the variant
    tb = "table7b_risk_budget_tau"
    taus = ["tau = 0", "tau = 0.02", "tau = 0.05", "tau = 0.1", "tau = 0.2"]
    rb = "AI-Ensemble (PPK risk)"
    add("Table 9 Sharpe", row("Sharpe", [fmt(v(tb, (t, rb), "Sharpe")) for t in taus]))
    add("Table 9 CAGR", row("CAGR %", [fmt(v(tb, (t, rb), "CAGR (%)")) for t in taus]))
    add("Table 9 DD", row("Max DD %", [fmt(v(tb, (t, rb), "Max DD (%)"), ".1f") for t in taus]))
    add("Table 9 binds", row("Cap binds, % of months", [fmt(v(tb, (t, rb), "Cap binds (% of months)"), ".0f") for t in taus]))
    add("Text ex-ante vol", f"(ex-ante volatility {fmt(v(tb, ('tau = 0.05', rb), 'Ex-ante vol (%)'), '.1f')}% against "
                           f"{fmt(v(tb, ('tau = 0.05', rb), 'PPK ex-ante vol (%)'), '.1f')}%")
    add("Text cap binds", f"it binds in only {fmt(v(tb, ('tau = 0.05', rb), 'Cap binds (% of months)'), '.0f')}% of months")

    # ---- Table 10: external validation
    ext, ext_t = "table12_external_validation", "table12b_external_tests"
    ext_rows = [("AI-Ensemble (risk-capped)", "AI-Ensemble (risk-capped)"), ("MV-Historical (risk-capped)", "MV-Historical (risk-capped)"),
                ("AI-Ensemble", "AI-Ensemble (γ = 5)"), ("Home-biased 70/30", "Home-biased 70/30"), ("Equal weight (1/N)", "Equal weight (1/N)")]
    for key, label in ext_rows:
        cells = []
        for mkt in ["Germany", "Italy"]:
            cells += [fmt(v(ext, (mkt, key), "Sharpe")), fmt(v(ext, (mkt, key), "CAGR (%)"), ".1f"),
                      fmt(v(ext, (mkt, key), "Max DD (%)"), ".1f")]
        add(f"Table 10 {key}", row(label, cells))
    p = lambda m, t: fmt(v(ext_t, (m, t), "p-value (one-sided)"), ".3f")
    h1, h2 = "AI-Ensemble (risk-capped) vs Home-biased 70/30", "AI-Ensemble (risk-capped) vs Equal weight (1/N)"
    add("Text H1", f"(H1; p = {p('Germany', h1)} and {p('Italy', h1)})")
    add("Abstract H1", f"(p = {p('Germany', h1)} and {p('Italy', h1)})")
    add("Text H2", f"(p = {fmt(v(ext_t, ('Germany', h2), 'p-value (one-sided)'))} and {fmt(v(ext_t, ('Italy', h2), 'p-value (one-sided)'))})")
    r2 = "Pooled out-of-sample R2 of AI-Ensemble (%)"
    add("Text external R2", f"pooled R² is {fmt(v(ext_t, ('Germany', r2), 'Sharpe diff'), '.1f')}% and "
                            f"{fmt(v(ext_t, ('Italy', r2), 'Sharpe diff'), '.1f')}%")

    # ---- Table 11: regimes
    rp = "table8_regime_profile"
    for r in ["Calm", "Rising rates", "Stress"]:
        add(f"Table 11 {r}", row(r, [fmt(v(rp, r, "Months"), ".0f"), fmt(v(rp, r, "vix"), ".1f"), fmt(v(rp, r, "d_pl10y"), "+.2f"),
                                     fmt(v(rp, r, "term_spread")), fmt(v(rp, r, "next-month Polish equities (%)")),
                                     fmt(v(rp, r, "next-month Polish gov. bonds (%)"))]))

    # ---- key numbers in the text and the abstract
    S = lambda k, c="Sharpe": v(t3, k, c)
    main, rbm, ppk = "AI-Ensemble", "AI-Ensemble (PPK risk)", "PPK 70/30"
    add("Abstract main Sharpe", f"Sharpe ratio ({fmt(S(main))} vs {fmt(S(ppk))})")
    add("Abstract variant", f"earns {fmt(S(rbm, 'CAGR (%)'), '.1f')}% a year against {fmt(S(ppk, 'CAGR (%)'), '.1f')}%, with a maximum "
                            f"drawdown of {fmt(S(rbm, 'Max DD (%)'), '.1f')}% against {fmt(S(ppk, 'Max DD (%)'), '.1f')}% "
                            f"(Sharpe {fmt(S(rbm))}; bootstrap p = {fmt(v(t4, 'AI-Ensemble (PPK risk) vs PPK 70/30', 'p-value (one-sided)'), '.3f')})")
    add("Abstract R2", f"pooled out-of-sample R² {fmt(v('table2b_forecast_accuracy_pooled', 'ENS', 'R2_oos (%)'))}%")
    add("Text vol cut", f"{fmt(100 * (1 - S(main, 'Vol (%)') / S(ppk, 'Vol (%)')), '.0f')}% lower volatility")
    add("Text DD gap", f"a drawdown {fmt(S(main, 'Max DD (%)') - S(ppk, 'Max DD (%)'), '.1f')} points smaller")
    add("Text CVaR gap", f"a monthly CVaR {fmt(S(main, 'CVaR 5% (m, %)') - S(ppk, 'CVaR 5% (m, %)'), '.1f')} points lower")
    add("Text CAGR gap", f"{fmt(S(ppk, 'CAGR (%)') - S(main, 'CAGR (%)'), '.1f')}-point lower CAGR")
    ra = "table7_risk_aversion_sensitivity"
    add("Text equity share", f"held only {fmt(v(ra, ('gamma = 5', 'AI-Ensemble'), 'Avg equity (%)'), '.0f')}% in equities")
    add("Text gamma", f"Sharpe ratio is {fmt(v(ra, ('gamma = 2', 'AI-Ensemble'), 'Sharpe'))} with γ = 2 and "
                      f"{fmt(v(ra, ('gamma = 10', 'AI-Ensemble'), 'Sharpe'))} with γ = 10")
    add("Text tau 0", f"it drops to {fmt(v(ra, ('tau = 0', 'AI-Ensemble'), 'Sharpe'))} while MV-Historical rises to "
                      f"{fmt(v(ra, ('tau = 0', 'MV-Historical'), 'Sharpe'))}")
    add("Text MV-Hist", f"historical means reaches a Sharpe ratio of {fmt(S('MV-Historical'))} and naive 1/N {fmt(S('Equal weight (1/N)'))}")
    add("Text vol-managed", f"Volatility-managing the PPK fund does not help (Sharpe {fmt(S('Vol-managed PPK (EWMA)'))})")
    add("Text variant vs hist", f"historical means ({fmt(S('MV-Historical (PPK risk)', 'CAGR (%)'), '.1f')}%; Table 4) or AR(1) forecasts "
                                f"(Sharpe {fmt(S('AR(1) (PPK risk)'))}; p = {fmt(v(t4, 'AI-Ensemble (PPK risk) vs AR(1) (PPK risk)', 'p-value (one-sided)'))})")
    cs = "table6_cost_sensitivity"
    add("Text costs variant", f"survives 100 bp costs (Sharpe {fmt(v(cs, 100, rbm))})")
    add("Text costs main", f"Sharpe ratio ({fmt(v(cs, 100, main))}) falls below the PPK fund's ({fmt(v(cs, 100, ppk))})")
    add("Text DSR variant", f"highest deflated Sharpe ratio ({fmt(v(dsr, rbm, 'DSR'))})")
    add("Text DSR PPK", f"even PPK scores {fmt(v(dsr, ppk, 'DSR'))}")
    imp = "table10_permutation_importance"
    add("Text importance", f"**The VIX** ({fmt(v(imp, 'vix', 'MSE increase (%)'))}% MSE increase when permuted) and **the 1-month "
                           f"USD/PLN change** ({fmt(v(imp, 'usdpln_1m', 'MSE increase (%)'))}%)".replace("**", ""))
    add("Text importance regimes", f"included ({fmt(v(imp, 'regime probabilities', 'MSE increase (%)'))}%)")
    add("Text importance rv", f"hurts* out of sample ({fmt(v(imp, 'rv_pleq_1m', 'MSE increase (%)'))}%)")
    rc = "table9_regime_conditional_excess_return"
    add("Text stress main", f"earned {fmt(v(rc, main, 'Stress'), '.1f')}% annualised excess return, against "
                            f"{fmt(v(rc, ppk, 'Stress'), '+.1f')}% for the PPK fund")
    add("Text stress variant", f"{fmt(v(rc, rbm, 'Stress'), '+.1f')}% after stress")
    w = pd.read_csv(ROOT / "results" / "app" / "weights.csv", index_col=[0, 1], parse_dates=[1])
    held22 = lambda s: w.loc[s]["PL_BOND"][(w.loc[s].index >= "2021-12-31") & (w.loc[s].index <= "2022-11-30")].mean()
    add("Text bonds 2022 main", f"held {fmt(100 * held22('AI-Ensemble'), '.0f')}% in bonds through 2022")
    add("Text bonds 2022 variant", f"({fmt(100 * held22('AI-Ensemble (PPK risk)'), '.0f')}% in bonds during 2022")
    return out


def word_counts(text: str) -> tuple[int, int]:
    body = text.split("## 1. Introduction")[1].split("## References")[0]
    lines = [l for l in body.splitlines() if not l.startswith(("|", "![", "*Table", "*Figure"))]
    abstract = text.split("## Abstract")[1].split("## 1.")[0]
    return len(re.findall(r"\S+", " ".join(lines))), len(re.findall(r"\S+", abstract.replace("---", "")))


def main() -> int:
    text = PAPER.read_text().replace("**", "")
    failures = [(d, t) for d, t in checks() if t.replace("**", "") not in text]
    n = len(checks())
    body, abstract = word_counts(PAPER.read_text())
    if not 2000 <= body <= 3000:
        failures.append(("Word limit", f"body has {body} words (allowed 2,000-3,000)"))
    if abstract > 250:
        failures.append(("Abstract limit", f"abstract has {abstract} words (allowed 250)"))
    for d, t in failures:
        print(f"MISMATCH  {d}:\n    expected in manuscript: {t}")
    print(f"{n - len([f for f in failures if f[0] not in ('Word limit', 'Abstract limit')])}/{n} numbers match; "
          f"body {body} words, abstract {abstract} words.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
