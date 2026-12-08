"""Leakage and timing tests. Run with:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ppk import config as C  # noqa: E402
from ppk import data, features, models, portfolio  # noqa: E402


@pytest.fixture(scope="module")
def d():
    return data.build_monthly()


def _truncate(d, end):
    out = dict(d)
    out["returns"] = d["returns"].loc[:end]
    out["cash"] = d["cash"].loc[:end]
    out["market"] = d["market"].loc[:end]
    out["daily_pln"] = d["daily_pln"].loc[:end]
    out["daily"] = d["daily"].loc[:end]
    return out


def test_features_do_not_use_future_data(d):
    """Features dated t must be identical whether or not data after t exists."""
    cut = pd.Timestamp("2019-06-30")
    full, _ = features.build_panel(d)
    trunc, _ = features.build_panel(_truncate(d, cut))
    cols = features.ASSET_FEATURES + features.MARKET_FEATURES
    a = full.loc[:cut, cols]
    b = trunc.loc[:cut, cols]
    pd.testing.assert_frame_equal(a, b)


def test_target_is_next_month_excess_return(d):
    panel, _ = features.build_panel(d)
    t = pd.Timestamp("2018-03-31")
    expected = d["returns"].loc["2018-04-30", "PL_EQ"] - d["cash"].loc["2018-04-30"]
    assert np.isclose(panel.loc[(t, "PL_EQ"), "target"], expected)


def test_cv_splits_are_ordered_and_purged():
    dates = pd.date_range("2011-01-31", periods=100, freq="ME")
    for tr, va in models.date_cv_splits(dates, n_splits=4, gap=1):
        assert tr.max() < va.min()
        gap_months = (pd.Timestamp(va.min()).to_period("M") - pd.Timestamp(tr.max()).to_period("M")).n
        assert gap_months >= 2  # at least one purged month between blocks


def test_backtest_uses_next_month_returns(d):
    R, cash = d["returns"], d["cash"]
    t = pd.Timestamp("2017-05-31")
    w = pd.DataFrame([[1.0, 0, 0, 0]], index=[t], columns=C.ASSETS)
    bt = portfolio.backtest(w, R, cash, cost_bps=0)
    assert bt.index[0] == pd.Timestamp("2017-06-30")
    assert np.isclose(bt["gross"].iloc[0], R.loc["2017-06-30", "PL_EQ"])


def test_optimiser_respects_constraints():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(60, 4)) * 0.03
    sigma = np.cov(a.T)
    w = portfolio.mean_variance(np.array([0.05, 0.05, 0.05, 0.05]), sigma, np.zeros(4))
    assert (w >= -1e-9).all() and w.sum() <= 1 + 1e-9
    assert w[:2].sum() <= C.MAX_EQUITY_WEIGHT + 1e-6
    assert w[3] <= C.MAX_GOLD_WEIGHT + 1e-6


def test_diebold_mariano_direction():
    """A model with clearly smaller errors gets a large positive DM statistic and a small p-value;
    identical losses give no evidence either way."""
    from ppk.metrics import diebold_mariano

    rng = np.random.default_rng(0)
    y = rng.normal(size=300)
    good = (y - (y + rng.normal(scale=0.3, size=300))) ** 2
    bad = (y - rng.normal(size=300)) ** 2
    res = diebold_mariano(bad, good)
    assert res["DM stat"] > 3 and res["p-value (one-sided)"] < 0.01
    assert np.isnan(diebold_mariano(bad, bad)["DM stat"])   # zero loss difference: no test


def test_deflated_sharpe_below_probabilistic():
    """Deflating for many trials can only lower the probability that the Sharpe ratio is real."""
    from ppk.metrics import expected_max_sharpe, probabilistic_sharpe

    rng = np.random.default_rng(1)
    x = rng.normal(0.01, 0.03, size=130)
    trials = rng.normal(0.15, 0.05, size=11)
    sr0 = expected_max_sharpe(trials)
    assert sr0 > 0
    assert probabilistic_sharpe(x, sr0) < probabilistic_sharpe(x, 0.0)
    assert expected_max_sharpe(trials[:1]) == 0.0


def test_risk_budget_never_riskier_than_ppk():
    """The PPK-risk portfolio respects every limit and its ex-ante volatility never exceeds the
    PPK-style fund's, measured with the covariance known at the decision date."""
    rng = np.random.default_rng(2)
    sig = np.cov(rng.normal(0, [0.06, 0.04, 0.02, 0.04], size=(120, 4)).T)
    wb = np.array([portfolio.STATIC["PPK 70/30"][a] for a in C.ASSETS])
    mu = np.array([0.02, 0.015, 0.005, 0.01])
    for frac in [0.5, 0.8, 1.0]:
        w = portfolio.max_return_risk_budget(mu, sig, np.zeros(4), frac ** 2 * wb @ sig @ wb)
        assert w @ sig @ w <= frac ** 2 * wb @ sig @ wb * (1 + 1e-6)
        assert w.min() >= -1e-9 and w.sum() <= 1 + 1e-9
        assert w[[0, 1]].sum() <= C.MAX_EQUITY_WEIGHT + 1e-9 and w.max() <= C.MAX_ASSET_WEIGHT + 1e-9


def test_savings_in_today_money():
    """Zero returns and flat prices give back exactly what was paid; doubling prices halves early payments' real cost."""
    from ppk import metrics
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    assert metrics.savings_value(pd.Series(0.0, index=dates), 100.0) == pytest.approx(400.0)
    flat = pd.Series(100.0, index=pd.date_range("2019-12-31", periods=5, freq="ME"))
    assert metrics.paid_in_today_money(dates, 100.0, flat) == pytest.approx(400.0)
    rising = flat.copy()
    rising.iloc[-1] = 200.0   # prices double in the last month
    assert metrics.paid_in_today_money(dates, 100.0, rising) == pytest.approx(800.0)


def test_external_market_features_do_not_use_future_data():
    """The external-validation data (Italy) pass the same look-ahead check as the Polish data."""
    from ppk import external

    d_it = external.build_monthly("Italy")
    cut = pd.Timestamp("2019-06-30")
    full, _ = features.build_panel(d_it)
    trunc, _ = features.build_panel(_truncate(d_it, cut))
    cols = features.ASSET_FEATURES + features.MARKET_FEATURES
    pd.testing.assert_frame_equal(full.loc[:cut, cols], trunc.loc[:cut, cols])


def test_vol_managed_weights_use_past_data_only(d):
    """The EWMA volatility-managed benchmark at t must not change when later data are deleted."""
    excess = d["returns"].sub(d["cash"], axis=0)
    dates = excess.index[24:]
    cut = dates[40]
    full = portfolio.vol_managed_weights(dates, excess)
    trunc = portfolio.vol_managed_weights(dates[dates <= cut], excess.loc[:cut])
    pd.testing.assert_frame_equal(full.loc[:cut], trunc)
    assert (full.sum(axis=1) <= 1 + 1e-12).all()
