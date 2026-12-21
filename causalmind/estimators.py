"""Effect estimators for a binary exposure and binary outcome (effect = risk difference on the
treated, ATT: "among customers who ARE exposed, how much churn does the exposure cause?").

Three estimators are provided so the engine can show whether they agree:
  naive      difference in raw means (what a dashboard shows)
  regression outcome model, standardized to the treated
  aipw       augmented IPW (doubly robust: consistent if EITHER the outcome model OR the
             propensity model is right)
Uncertainty comes from the nonparametric bootstrap.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression


def design_matrix(df: pd.DataFrame, cols, categorical=("segment", "region"), spline_cols=("month",),
                  count_cols=("ticket_count",), count_cap=4):
    """Numeric design matrix: dummies for categoricals, standardized numerics, month as dummies,
    counts as capped dummies (a count that proxies a binary cause is highly non-linear)."""
    parts = []
    for c in cols:
        if c in categorical:
            parts.append(pd.get_dummies(df[c].astype(str), prefix=c, drop_first=True).astype(float))
        elif c in spline_cols:
            parts.append(pd.get_dummies(df[c].astype(int), prefix=c, drop_first=True).astype(float))
        elif c in count_cols:
            capped = df[c].astype(int).clip(upper=count_cap)
            d = pd.get_dummies(capped, prefix=c).reindex(
                columns=[f"{c}_{k}" for k in range(count_cap + 1)], fill_value=0).astype(float)
            parts.append(d.iloc[:, 1:])
        else:
            x = df[c].astype(float)
            if c == "order_volume":
                x = np.log(x)
            parts.append(((x - x.mean()) / (x.std() + 1e-9)).rename(c).to_frame())
    if not parts:
        return np.zeros((len(df), 0))
    return pd.concat(parts, axis=1).to_numpy()


def _fit_logit(X, y, C=1e4):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = LogisticRegression(C=C, max_iter=400)
        m.fit(X, y) if X.shape[1] else None
    return m


def _prob(model, X, y_fallback):
    if X.shape[1] == 0:
        return np.full(len(X), y_fallback.mean())
    return model.predict_proba(X)[:, 1]


@dataclass
class Estimate:
    naive: float
    regression: float
    aipw: float
    n_treated: int
    n_control: int


def estimate_att(df, treatment, outcome, adjust, clip=(0.01, 0.99)) -> Estimate:
    t = df[treatment].to_numpy().astype(int)
    y = df[outcome].to_numpy().astype(float)
    X = design_matrix(df, adjust)
    naive = y[t == 1].mean() - y[t == 0].mean()

    # outcome model fit on controls only -> predicts untreated risk m0(X)
    if X.shape[1]:
        m0m = _fit_logit(X[t == 0], y[t == 0])
        m0 = m0m.predict_proba(X)[:, 1]
        pm = _fit_logit(X, t)
        e = np.clip(pm.predict_proba(X)[:, 1], *clip)
    else:
        m0 = np.full(len(df), y[t == 0].mean())
        e = np.full(len(df), t.mean())

    reg = float((y[t == 1] - m0[t == 1]).mean())
    p_t = t.mean()
    w = e / (1 - e)
    psi = (t * (y - m0) - (1 - t) * w * (y - m0)) / p_t
    aipw = float(psi.mean())
    return Estimate(float(naive), reg, aipw, int(t.sum()), int((1 - t).sum()))


def bootstrap_att(df, treatment, outcome, adjust, n_boot=60, seed=0, which="aipw"):
    """Bootstrap the chosen estimator. Returns array of replicates."""
    rng = np.random.default_rng(seed)
    n = len(df)
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        est = estimate_att(df.iloc[idx].reset_index(drop=True), treatment, outcome, adjust)
        out[b] = getattr(est, which)
    return out


def summarize(point, reps, alpha=0.05):
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    se = reps.std(ddof=1)
    z = point / se if se > 0 else np.inf
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "se": float(se), "p": float(p)}


# ----------------------------------------------------------- sensitivity analysis
def e_value(risk_ratio: float) -> float:
    """VanderWeele-Ding E-value: the minimum strength of association (risk-ratio scale) an
    unmeasured confounder must have with BOTH exposure and outcome to fully explain away
    the observed risk ratio."""
    rr = risk_ratio if risk_ratio >= 1 else 1 / risk_ratio
    return float(rr + np.sqrt(rr * (rr - 1)))


def risk_ratio_from_rd(rd: float, baseline_risk: float) -> float:
    return (baseline_risk + rd) / max(baseline_risk, 1e-9)


# ----------------------------------------------------------- refutation tests
def placebo_refutation(df, treatment, outcome, adjust, n_rep=20, seed=1):
    """Permute the treatment: the estimated effect should be ~0. Returns (mean, sd, pass)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_rep):
        d = df.copy()
        d[treatment] = rng.permutation(d[treatment].to_numpy())
        vals.append(estimate_att(d, treatment, outcome, adjust).aipw)
    vals = np.array(vals)
    return float(vals.mean()), float(vals.std(ddof=1)), bool(abs(vals.mean()) < 2.5 * vals.std(ddof=1) / np.sqrt(len(vals)) + 0.004)


def random_common_cause_refutation(df, treatment, outcome, adjust, base, seed=2):
    """Add a pure-noise covariate: the estimate should not move."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["noise_cause"] = rng.normal(size=len(d))
    new = estimate_att(d, treatment, outcome, adjust + ["noise_cause"]).aipw
    return float(new), bool(abs(new - base) < 0.006)


def subset_refutation(df, treatment, outcome, adjust, base, seed=3, frac=0.7):
    rng = np.random.default_rng(seed)
    d = df.iloc[rng.random(len(df)) < frac].reset_index(drop=True)
    new = estimate_att(d, treatment, outcome, adjust).aipw
    return float(new), bool(abs(new - base) < 0.012)
