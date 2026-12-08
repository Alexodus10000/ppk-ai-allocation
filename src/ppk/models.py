"""Regime detection and return-forecasting models, estimated walk-forward.

Protocol (no look-ahead):
* Re-estimation dates ``T`` every ``REFIT_EVERY`` months from ``OOS_START``.
* At ``T`` the training set is every panel row dated ``t <= T - 1 month``,
  i.e. every row whose target (the return of month ``t+1``) is known at ``T``.
* Hyper-parameters are tuned *inside* that training set with an expanding
  time-series cross-validation that splits on dates (not rows) and purges a
  ``CV_GAP``-month gap between training and validation blocks.
* The fitted models forecast the decision dates ``T, ..., T + REFIT_EVERY - 1``.
"""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .features import REGIME_FEATURES, feature_columns

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ML_MODELS = ["RIDGE", "RF", "GBM", "MLP"]
ENSEMBLE_MEMBERS = ["RF", "GBM", "MLP"]
ALL_FORECASTS = ["HIST", "AR"] + ML_MODELS + ["ENS"]   # AR = classical time-series benchmark


# --------------------------------------------------------------------------- regimes
class RegimeModel:
    """Gaussian-mixture regimes on standardised market-state variables.

    States are relabelled by their average VIX so that regime 0 is always the
    calmest and regime ``K-1`` the most stressed - this keeps labels comparable
    across re-estimations.
    """

    def __init__(self, n_regimes: int = C.N_REGIMES, seed: int = C.SEED):
        self.k = n_regimes
        self.seed = seed

    def fit(self, state: pd.DataFrame) -> "RegimeModel":
        x = state[REGIME_FEATURES].dropna()
        self.mu_, self.sd_ = x.mean(), x.std()
        z = (x - self.mu_) / self.sd_
        self.gmm_ = GaussianMixture(
            self.k, covariance_type="full", n_init=10, random_state=self.seed
        ).fit(z.values)
        vix_means = [self.gmm_.means_[j][REGIME_FEATURES.index("vix")] for j in range(self.k)]
        self.order_ = np.argsort(vix_means)
        return self

    def predict_proba(self, state: pd.DataFrame) -> pd.DataFrame:
        x = state[REGIME_FEATURES]
        ok = x.notna().all(axis=1)
        z = (x[ok] - self.mu_) / self.sd_
        p = self.gmm_.predict_proba(z.values)[:, self.order_]
        out = pd.DataFrame(np.nan, index=state.index, columns=[f"regime_{j}" for j in range(self.k)])
        out.loc[ok] = p
        return out


# --------------------------------------------------------------------------- models
def _mlp(seed: int, hidden=(16,), alpha=0.1):
    net = MLPRegressor(
        hidden_layer_sizes=hidden, alpha=alpha, learning_rate_init=1e-3, max_iter=2000,
        early_stopping=True, validation_fraction=0.2, n_iter_no_change=30, random_state=seed,
    )
    return TransformedTargetRegressor(make_pipeline(StandardScaler(), net), transformer=StandardScaler())


class SeedEnsemble:
    """Average of identically configured networks with different seeds (variance reduction)."""

    def __init__(self, n_seeds=5, **kw):
        self.n_seeds, self.kw = n_seeds, kw

    def fit(self, X, y):
        self.models_ = [_mlp(C.SEED + s, **self.kw).fit(X, y) for s in range(self.n_seeds)]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models_], axis=0)


@dataclass
class Spec:
    build: callable
    grid: dict = field(default_factory=dict)


SPECS = {
    "RIDGE": Spec(
        lambda alpha=10.0: make_pipeline(StandardScaler(), Ridge(alpha=alpha)),
        {"alpha": [1.0, 10.0, 100.0, 1000.0]},
    ),
    "RF": Spec(
        lambda max_depth=3, min_samples_leaf=20: RandomForestRegressor(
            n_estimators=300, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
            max_features=0.5, random_state=C.SEED, n_jobs=-1,
        ),
        {"max_depth": [2, 4], "min_samples_leaf": [10, 30]},
    ),
    "GBM": Spec(
        lambda max_depth=2, n_estimators=150: GradientBoostingRegressor(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.02,
            subsample=0.7, min_samples_leaf=20, loss="huber", random_state=C.SEED,
        ),
        {"max_depth": [1, 2], "n_estimators": [100, 300]},
    ),
    "MLP": Spec(
        lambda hidden=(16,), alpha=0.1: _mlp(C.SEED, hidden=hidden, alpha=alpha),
        {"hidden": [(8,), (32, 16)], "alpha": [0.1, 1.0]},
    ),
}


def date_cv_splits(dates: pd.DatetimeIndex, n_splits: int = C.CV_SPLITS, gap: int = C.CV_GAP):
    """Expanding-window CV on unique dates with a purge gap. Yields (train_dates, val_dates)."""
    u = np.array(sorted(pd.unique(dates)))
    fold = len(u) // (n_splits + 1)
    for i in range(1, n_splits + 1):
        tr_end = i * fold
        va_start, va_end = tr_end + gap, min((i + 1) * fold + gap, len(u))
        if va_start >= va_end:
            continue
        yield u[:tr_end], u[va_start:va_end]


def tune(name: str, X: pd.DataFrame, y: pd.Series) -> dict:
    """Grid search with date-based, purged time-series CV; returns the best parameters."""
    spec = SPECS[name]
    keys = list(spec.grid)
    dates = X.index.get_level_values("date")
    best, best_mse = {}, np.inf
    for combo in itertools.product(*spec.grid.values()):
        params = dict(zip(keys, combo))
        errs = []
        for tr, va in date_cv_splits(dates):
            itr, iva = dates.isin(tr), dates.isin(va)
            m = spec.build(**params).fit(X[itr], y[itr])
            errs.append(np.mean((y[iva] - m.predict(X[iva])) ** 2))
        mse = float(np.mean(errs))
        if mse < best_mse:
            best, best_mse = params, mse
    return best


def fit_final(name: str, params: dict, X, y):
    if name == "MLP":  # final MLP = 5-seed ensemble with the tuned architecture
        return SeedEnsemble(**params).fit(X, y)
    return SPECS[name].build(**params).fit(X, y)


# --------------------------------------------------------------------------- walk-forward
def walk_forward(panel: pd.DataFrame, state: pd.DataFrame, verbose: bool = True) -> dict:
    """Run the full out-of-sample exercise.

    Returns a dict with
        ``forecasts`` (date, asset) x model frame of expected next-month excess returns
        ``regimes``   date x regime posterior probabilities (out of sample)
        ``params``    tuned hyper-parameters per refit and model
        ``fits``      per-refit fitted models and the rows they forecast (for importance)
    """
    all_dates = panel.index.get_level_values("date").unique().sort_values()
    oos_dates = all_dates[all_dates >= pd.Timestamp(C.OOS_START)]
    refit_dates = oos_dates[:: C.REFIT_EVERY]
    cols = feature_columns()

    fc_blocks, reg_blocks, params_log, fits = [], [], [], []
    for i, T in enumerate(refit_dates):
        block = oos_dates[(oos_dates >= T)]
        if i + 1 < len(refit_dates):
            block = block[block < refit_dates[i + 1]]

        # ---- unsupervised regimes: fitted on market states observed up to T
        reg = RegimeModel().fit(state.loc[:T])
        probs = reg.predict_proba(state.loc[: block[-1]])
        reg_blocks.append(probs.loc[block])

        df = panel.join(probs, on="date")
        train = df[(df.index.get_level_values("date") < T) & df["target"].notna()]
        test = df[df.index.get_level_values("date").isin(block)]
        Xtr, ytr, Xte = train[cols], train["target"], test[cols]

        out = pd.DataFrame(index=test.index)
        # Naive benchmark: expanding historical mean excess return of each asset.
        hist_mean = train.groupby(level="asset")["target"].mean()
        out["HIST"] = test.index.get_level_values("asset").map(hist_mean).values
        # Classical time-series benchmark: per-asset AR(1), i.e. OLS of next-month excess return
        # on this month's return, estimated on the same training rows.
        out["AR"] = ar1_forecast(train, test)

        models = {}
        for name in ML_MODELS:
            best = tune(name, Xtr, ytr)
            params_log.append({"refit": T.date(), "model": name, **{k: str(v) for k, v in best.items()}})
            models[name] = fit_final(name, best, Xtr, ytr)
            out[name] = models[name].predict(Xte)
        out["ENS"] = out[ENSEMBLE_MEMBERS].mean(axis=1)
        fc_blocks.append(out)
        fits.append({"refit": T, "models": models, "X": Xte, "y": test["target"]})
        if verbose:
            print(f"  refit {T.date()}: train rows {len(train):4d}, forecast months {len(block):2d}")

    forecasts = pd.concat(fc_blocks).sort_index()
    regimes = pd.concat(reg_blocks).sort_index()
    return {"forecasts": forecasts, "regimes": regimes, "params": pd.DataFrame(params_log), "fits": fits,
            "targets": panel["target"]}


def ar1_forecast(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Per-asset AR(1) forecasts: target_t = a + b * r_t, fitted by OLS on ``train``."""
    pred = pd.Series(np.nan, index=test.index)
    for a in C.ASSETS:
        tr = train.xs(a, level="asset")
        b1, b0 = np.polyfit(tr["mom_1"].values, tr["target"].values, 1)
        idx = test.index.get_level_values("asset") == a
        pred[idx] = b0 + b1 * test.loc[idx, "mom_1"].values
    return pred.values


def forecast_metrics(forecasts: pd.DataFrame, targets: pd.Series) -> pd.DataFrame:
    """Out-of-sample R^2 relative to the historical mean (Campbell & Thompson, 2008) and hit rates."""
    df = forecasts.join(targets.rename("y")).dropna(subset=["y"])
    rows = []
    for scope, g in [("All assets", df)] + [(C.ASSET_LABELS[a], df.xs(a, level="asset", drop_level=False))
                                            for a in C.ASSETS]:
        sse_hist = ((g["y"] - g["HIST"]) ** 2).sum()
        for m in ALL_FORECASTS:
            sse = ((g["y"] - g[m]) ** 2).sum()
            rows.append({
                "Scope": scope, "Model": m,
                "R2_oos (%)": 100 * (1 - sse / sse_hist),
                "Hit rate (%)": 100 * np.mean(np.sign(g[m]) == np.sign(g["y"])),
                "Corr(f, y)": np.corrcoef(g[m], g["y"])[0, 1] if g[m].std() > 0 else np.nan,
            })
    return pd.DataFrame(rows)


def permutation_importance_oos(fits: list, n_repeats: int = 5, seed: int = C.SEED) -> pd.DataFrame:
    """Out-of-sample permutation importance of the ML ensemble, by feature group.

    For every refit block the feature group is permuted across the block's rows
    and the increase in squared forecast error of the ensemble is recorded.
    """
    from .features import ASSET_FEATURES, MARKET_FEATURES, ASSET_DUMMIES

    groups = {f: [f] for f in ASSET_FEATURES + MARKET_FEATURES}
    groups["regime probabilities"] = [f"regime_{k}" for k in range(C.N_REGIMES)]
    groups["asset identity"] = ASSET_DUMMIES
    rng = np.random.default_rng(seed)

    def ens_pred(models, X):
        return np.mean([models[m].predict(X) for m in ENSEMBLE_MEMBERS], axis=0)

    base_sse, delta = 0.0, {g: 0.0 for g in groups}
    for f in fits:
        X, y = f["X"], f["y"]
        ok = y.notna().values
        X, y = X[ok], y[ok].values
        if len(y) == 0:
            continue
        base = np.sum((y - ens_pred(f["models"], X)) ** 2)
        base_sse += base
        for g, cols in groups.items():
            inc = 0.0
            for _ in range(n_repeats):
                Xp = X.copy()
                perm = rng.permutation(len(Xp))
                Xp[cols] = Xp[cols].values[perm]
                inc += np.sum((y - ens_pred(f["models"], Xp)) ** 2) - base
            delta[g] += inc / n_repeats
    imp = pd.Series(delta) / base_sse * 100
    return imp.sort_values(ascending=False).rename("MSE increase (%)").to_frame()


def diebold_mariano_table(forecasts: pd.DataFrame, targets: pd.Series) -> pd.DataFrame:
    """Diebold-Mariano tests of each model against the historical mean.

    Pooled: the squared errors of the four assets are summed by month, giving one loss series
    per model; per asset: the asset's own monthly squared errors.
    """
    from .metrics import diebold_mariano

    df = forecasts.join(targets.rename("y")).dropna(subset=["y"])
    out = {}
    for m in [x for x in ALL_FORECASTS if x != "HIST"]:
        row = {}
        se = (df[[m, "HIST"]].rsub(df["y"], axis=0)) ** 2
        pooled = se.groupby(level="date").sum()
        res = diebold_mariano(pooled["HIST"].values, pooled[m].values)
        row["DM (all assets)"] = res["DM stat"]
        row["p-value (all)"] = res["p-value (one-sided)"]
        for a in C.ASSETS:
            g = se.xs(a, level="asset")
            row[f"DM {C.ASSET_LABELS[a]}"] = diebold_mariano(g["HIST"].values, g[m].values)["DM stat"]
        out[m] = row
    return pd.DataFrame(out).T
