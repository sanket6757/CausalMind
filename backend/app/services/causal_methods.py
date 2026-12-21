"""Causal inference methods for a binary treatment on tabular data.

Estimands: ATE (average effect over everyone) and ATT (average effect on the treated), as a *risk difference* for binary
outcomes or a mean difference for continuous outcomes. Every number is conditional on the stated assumptions; nothing here
proves causation. Uncertainty comes from the nonparametric bootstrap unless stated otherwise."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import NearestNeighbors

from ..core.errors import AppError

warnings.filterwarnings("ignore")
CLIP = (0.01, 0.99)


# ------------------------------------------------------------------ data preparation
@dataclass
class Data:
    t: np.ndarray
    y: np.ndarray
    X: np.ndarray
    names: list
    binary_y: bool
    raw: pd.DataFrame          # covariate columns (original form), aligned with rows

    @property
    def n(self):
        return len(self.t)

    def take(self, idx) -> "Data":
        return Data(self.t[idx], self.y[idx], self.X[idx], self.names, self.binary_y, self.raw.iloc[idx])


def make_X(df: pd.DataFrame, cols: list[str], max_levels=20):
    parts, names = [], []
    for c in cols:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            x = s.astype(float)
            x = x.fillna(x.median() if x.notna().any() else 0.0)
            sd = x.std(ddof=0)
            parts.append(((x - x.mean()) / sd if sd > 0 else x * 0).to_numpy()[:, None])
            names.append(c)
        else:
            top = s.astype(str).value_counts().index[:max_levels]
            s2 = s.astype(str).where(s.astype(str).isin(top), "__other__")
            dm = pd.get_dummies(s2, prefix=c, drop_first=True, dtype=float)
            if dm.shape[1]:
                parts.append(dm.to_numpy())
                names += list(dm.columns)
    X = np.hstack(parts) if parts else np.zeros((len(df), 0))
    return X, names


def binarize(s: pd.Series, what: str) -> np.ndarray:
    u = pd.Series(s.dropna().unique())
    if len(u) != 2:
        raise AppError(f"{what} must be binary (two distinct values); found {len(u)}. Bin or threshold it first.", code="not_binary")
    if set(u.astype(float)) == {0.0, 1.0} if pd.api.types.is_numeric_dtype(s) else False:
        return s.astype(float).to_numpy()
    hi = sorted(u.tolist())[-1]
    return (s == hi).astype(float).to_numpy()


def prepare(df: pd.DataFrame, treatment: str, outcome: str, covariates: list[str]) -> Data:
    for c in [treatment, outcome, *covariates]:
        if c not in df.columns:
            raise AppError(f"Unknown column '{c}'", code="unknown_column")
    if treatment == outcome or treatment in covariates or outcome in covariates:
        raise AppError("Treatment, outcome and covariates must be different columns", code="bad_variables")
    d = df.dropna(subset=[treatment, outcome]).reset_index(drop=True)
    if len(d) < 100:
        raise AppError("Need at least 100 complete rows for causal estimation", code="too_few_rows")
    t = binarize(d[treatment], "Treatment")
    if min(t.sum(), len(t) - t.sum()) < 20:
        raise AppError("Need at least 20 treated and 20 control units", code="too_few_treated")
    if not pd.api.types.is_numeric_dtype(d[outcome]):
        raise AppError("Outcome must be numeric (or 0/1)", code="bad_outcome")
    y = d[outcome].astype(float).to_numpy()
    X, names = make_X(d, covariates)
    return Data(t, y, X, names, bool(set(np.unique(y)) <= {0.0, 1.0}), d[covariates].reset_index(drop=True))


# ------------------------------------------------------------------ nuisance models
def _reg(binary, flexible):
    if flexible:
        return HistGradientBoostingClassifier(max_depth=3, max_iter=120, learning_rate=0.1, random_state=0) if binary else \
            HistGradientBoostingRegressor(max_depth=3, max_iter=120, learning_rate=0.1, random_state=0)
    return LogisticRegression(C=10.0, max_iter=500) if binary else LinearRegression()


def _predict(m, X, binary):
    return m.predict_proba(X)[:, 1] if binary else m.predict(X)


def fit_outcome_models(D: Data, flexible=False, tr=None):
    """T-learner: separate outcome models for treated and controls. Returns (m1, m0) predict functions."""
    tr = np.ones(D.n, bool) if tr is None else tr
    out = []
    for arm in (1, 0):
        idx = tr & (D.t == arm)
        y = D.y[idx]
        if D.binary_y and len(np.unique(y)) < 2:           # degenerate arm: constant predictor
            c = float(y.mean())
            out.append(lambda X, c=c: np.full(len(X), c))
            continue
        m = _reg(D.binary_y, flexible).fit(D.X[idx], y) if D.X.shape[1] else None
        out.append((lambda X, m=m, c=float(y.mean()): _predict(m, X, D.binary_y) if m is not None else np.full(len(X), c)))
    return out[0], out[1]


def fit_propensity(D: Data, flexible=False, tr=None):
    tr = np.ones(D.n, bool) if tr is None else tr
    if not D.X.shape[1]:
        p = float(D.t[tr].mean())
        return lambda X: np.full(len(X), p)
    m = _reg(True, flexible).fit(D.X[tr], D.t[tr])
    return lambda X: np.clip(m.predict_proba(X)[:, 1], *CLIP)


def nuisances(D: Data, flexible=False, folds=1, seed=0):
    """Return m1, m0, e for every row. With folds>1 uses cross-fitting (predictions always out-of-fold)."""
    if folds <= 1:
        m1f, m0f = fit_outcome_models(D, flexible)
        ef = fit_propensity(D, flexible)
        return m1f(D.X), m0f(D.X), ef(D.X)
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, folds, D.n)
    m1, m0, e = np.zeros(D.n), np.zeros(D.n), np.zeros(D.n)
    for k in range(folds):
        te, trn = fold == k, fold != k
        m1f, m0f = fit_outcome_models(D, flexible, trn)
        ef = fit_propensity(D, flexible, trn)
        m1[te], m0[te], e[te] = m1f(D.X[te]), m0f(D.X[te]), ef(D.X[te])
    return m1, m0, e


# ------------------------------------------------------------------ estimators (each returns {"ate","att"})
def est_naive(D: Data, **_):
    d = D.y[D.t == 1].mean() - D.y[D.t == 0].mean()
    return {"ate": float(d), "att": float(d)}


def est_regression(D: Data, flexible=False, **_):
    m1, m0, _e = nuisances(D, flexible)
    ate = float(np.mean(m1 - m0))
    att = float(np.mean(D.y[D.t == 1] - m0[D.t == 1]))
    return {"ate": ate, "att": att}


def est_ipw(D: Data, flexible=False, **_):
    e = fit_propensity(D, flexible)(D.X)
    t, y = D.t, D.y
    w1, w0 = t / e, (1 - t) / (1 - e)
    ate = float((w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum())               # Hajek-normalised
    wc = (1 - t) * e / (1 - e)
    att = float(y[t == 1].mean() - (wc * y).sum() / wc.sum())
    return {"ate": ate, "att": att}


def est_aipw(D: Data, flexible=False, folds=1, **_):
    m1, m0, e = nuisances(D, flexible, folds)
    t, y = D.t, D.y
    psi = m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)
    p_t = t.mean()
    att = float(np.mean((t * (y - m0) - (1 - t) * e / (1 - e) * (y - m0)) / p_t))
    return {"ate": float(psi.mean()), "att": att}


def est_matching(D: Data, flexible=False, k=1, caliper_sd=0.2, **_):
    e = fit_propensity(D, flexible)(D.X)
    lg = np.log(e / (1 - e))
    cal = caliper_sd * lg.std()
    tr, co = np.where(D.t == 1)[0], np.where(D.t == 0)[0]

    def match(src, dst):
        nn = NearestNeighbors(n_neighbors=min(k, len(dst))).fit(lg[dst][:, None])
        dist, ind = nn.kneighbors(lg[src][:, None])
        ok = dist.min(axis=1) <= cal
        y_m = np.array([D.y[dst[row]].mean() for row in ind])
        return ok, y_m
    ok_t, ym_t = match(tr, co)
    ok_c, ym_c = match(co, tr)
    if ok_t.sum() < 10:
        raise AppError("Matching failed: too few treated units within the caliper (poor overlap)", code="poor_overlap")
    tau_t = D.y[tr][ok_t] - ym_t[ok_t]
    tau_c = ym_c[ok_c] - D.y[co][ok_c]
    ate = float(np.concatenate([tau_t, tau_c]).mean()) if ok_c.sum() else float(tau_t.mean())
    return {"ate": ate, "att": float(tau_t.mean()), "n_matched_treated": int(ok_t.sum()), "n_dropped_treated": int((~ok_t).sum())}


def est_stratification(D: Data, flexible=False, strata=5, **_):
    e = fit_propensity(D, flexible)(D.X)
    edges = np.unique(np.quantile(e, np.linspace(0, 1, strata + 1)))
    if len(edges) < 2:                    # propensity is constant (e.g. randomised / no covariates): one stratum
        b, edges = np.zeros(len(e), int), np.array([0.0, 1.0])
    else:
        b = np.clip(np.searchsorted(edges, e, side="right") - 1, 0, len(edges) - 2)
    num_a = den_a = num_t = den_t = 0.0
    for s in range(len(edges) - 1):
        m = b == s
        t1, t0 = m & (D.t == 1), m & (D.t == 0)
        if t1.sum() == 0 or t0.sum() == 0:
            continue
        diff = D.y[t1].mean() - D.y[t0].mean()
        num_a, den_a = num_a + m.sum() * diff, den_a + m.sum()
        num_t, den_t = num_t + t1.sum() * diff, den_t + t1.sum()
    if den_a == 0:
        raise AppError("Stratification failed: no stratum has both treated and control units", code="poor_overlap")
    return {"ate": float(num_a / den_a), "att": float(num_t / den_t)}


METHODS = {"naive": est_naive, "regression_adjustment": est_regression, "ipw": est_ipw, "aipw": est_aipw,
           "matching": est_matching, "stratification": est_stratification}
LABELS = {"naive": "Raw difference (no adjustment)", "regression_adjustment": "Regression adjustment (backdoor standardisation)",
          "ipw": "Inverse probability weighting", "aipw": "Doubly robust (AIPW)", "matching": "Propensity-score matching",
          "stratification": "Propensity stratification"}


def bootstrap(D: Data, methods: list[str], n_boot=100, seed=0, flexible=False) -> dict:
    """Shared bootstrap resamples for every method. Returns {method: {'ate': array, 'att': array}}."""
    rng = np.random.default_rng(seed)
    reps = {m: {"ate": [], "att": []} for m in methods}
    for _ in range(n_boot):
        idx = rng.integers(0, D.n, D.n)
        Db = D.take(idx)
        if Db.t.sum() < 5 or (1 - Db.t).sum() < 5:
            continue
        for m in methods:
            try:
                r = METHODS[m](Db, flexible=flexible)
                reps[m]["ate"].append(r["ate"])
                reps[m]["att"].append(r["att"])
            except Exception:
                pass
    return {m: {k: np.array(v) for k, v in d.items()} for m, d in reps.items()}


def interval(point: float, reps: np.ndarray, alpha=0.05) -> dict:
    """95% interval from bootstrap replicates.

    With few resamples (<200) the 2.5/97.5 percentiles are poorly estimated and come out too narrow, so the default is
    point +/- z*bootstrap-SE (stable at small B). With >=200 resamples the percentile interval is used. Both are returned."""
    if len(reps) < 10:
        return {"point": point, "se": None, "lo": None, "hi": None, "p": None, "n_boot": int(len(reps)), "method": "none"}
    se = float(reps.std(ddof=1))
    z = stats.norm.ppf(1 - alpha / 2)
    plo, phi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    use_pct = len(reps) >= 200
    lo, hi = (float(plo), float(phi)) if use_pct else (float(point - z * se), float(point + z * se))
    p = float(2 * (1 - stats.norm.cdf(abs(point) / se))) if se > 0 else 0.0
    return {"point": float(point), "se": se, "lo": lo, "hi": hi, "p": p, "n_boot": int(len(reps)),
            "method": "percentile" if use_pct else "normal-bootstrap-se", "lo_pct": float(plo), "hi_pct": float(phi)}


# ------------------------------------------------------------------ diagnostics
def overlap(D: Data, flexible=False) -> dict:
    e = fit_propensity(D, flexible)(D.X)
    out = {"min_treated": float(e[D.t == 1].min()), "max_control": float(e[D.t == 0].max()), "min": float(e.min()), "max": float(e.max()),
           "share_outside_05_95": float(((e < 0.05) | (e > 0.95)).mean()), "propensity": e,
           "ess_treated": float(D.t.sum() ** 2 / ((1 / e[D.t == 1]) ** 2).sum() * 0 + (np.sum(1 / e[D.t == 1]) ** 2) / np.sum((1 / e[D.t == 1]) ** 2)),
           "ess_control": float((np.sum(1 / (1 - e[D.t == 0])) ** 2) / np.sum((1 / (1 - e[D.t == 0])) ** 2))}
    out["ok"] = out["share_outside_05_95"] < 0.10 and out["ess_control"] > 30
    return out


def balance(D: Data, e: np.ndarray) -> list[dict]:
    w = D.t / e + (1 - D.t) / (1 - e)
    rows = []
    for j, nme in enumerate(D.names):
        x = D.X[:, j]
        x1, x0 = x[D.t == 1], x[D.t == 0]
        sd = np.sqrt((x1.var(ddof=1) + x0.var(ddof=1)) / 2) or 1.0
        smd = (x1.mean() - x0.mean()) / sd
        mw1 = np.average(x1, weights=w[D.t == 1]); mw0 = np.average(x0, weights=w[D.t == 0])
        rows.append({"covariate": nme, "smd_before": float(smd), "smd_after": float((mw1 - mw0) / sd)})
    return sorted(rows, key=lambda r: -abs(r["smd_before"]))


def e_value(rr: float) -> float:
    rr = rr if rr >= 1 else 1 / rr
    return float(rr + np.sqrt(rr * (rr - 1)))


def sensitivity(D: Data, ate: dict, att_point: float) -> dict:
    """E-value (VanderWeele & Ding) and Cinelli-Hazlett robustness value; plus a simple bias-tipping table."""
    out = {}
    if D.binary_y:
        p1 = float(D.y[D.t == 1].mean())
        p0 = max(p1 - att_point, 1e-4)
        rr = p1 / p0
    else:
        d = att_point / (D.y.std(ddof=1) or 1.0)
        rr = float(np.exp(0.91 * abs(d)))
        rr = rr if att_point >= 0 else 1 / rr
    out["risk_ratio_scale"] = float(rr)
    out["e_value_point"] = e_value(rr) if att_point != 0 else 1.0
    lo, hi = ate.get("lo"), ate.get("hi")
    if lo is not None:
        crosses = lo <= 0 <= hi
        bound = hi if att_point < 0 else lo
        if crosses:
            out["e_value_ci"] = 1.0
        else:
            if D.binary_y:
                rr_b = (p0 + bound) / p0 if att_point > 0 else p0 / (p0 + bound) if p0 + bound > 0 else 1
            else:
                rr_b = float(np.exp(0.91 * abs(bound / (D.y.std(ddof=1) or 1.0))))
            out["e_value_ci"] = e_value(max(rr_b, 1.0))
    # Cinelli & Hazlett robustness value from an OLS fit y ~ t + X
    try:
        import statsmodels.api as sm
        Z = sm.add_constant(np.column_stack([D.t, D.X]))
        r = sm.OLS(D.y, Z).fit()
        tval, dof = float(r.tvalues[1]), int(r.df_resid)
        f = abs(tval) / np.sqrt(dof)
        rv = 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)
        fcrit = stats.t.ppf(0.975, dof - 1) / np.sqrt(dof - 1)
        fq = max(f - fcrit, 0)
        out["robustness_value"] = float(rv)
        out["robustness_value_5pct"] = float(0.5 * (np.sqrt(fq ** 4 + 4 * fq ** 2) - fq ** 2))
        out["rv_note"] = ("An unobserved confounder explaining more than this share of the residual variance of BOTH treatment and "
                          "outcome could fully explain away the estimate (linear approximation).")
    except Exception:
        pass
    pt = ate["point"]
    out["tipping_table"] = [{"hidden_bias": float(b), "adjusted_effect": float(pt - b), "sign_flips": bool((pt - b) * pt < 0)}
                            for b in np.linspace(0, 1.5 * abs(pt), 7) * np.sign(pt or 1)]
    return out


def refute(D: Data, base_ate: float, seed=0, n_rep=15, flexible=False) -> dict:
    rng = np.random.default_rng(seed)
    pl = []
    for _ in range(n_rep):
        Dp = Data(rng.permutation(D.t), D.y, D.X, D.names, D.binary_y, D.raw)
        pl.append(est_aipw(Dp, flexible)["ate"])
    pl = np.array(pl)
    sd_y = D.y.std(ddof=1) or 1.0
    tol = max(2.5 * pl.std(ddof=1) / np.sqrt(len(pl)), 0.02 * sd_y)
    Dr = Data(D.t, D.y, np.column_stack([D.X, rng.normal(size=D.n)]), D.names, D.binary_y, D.raw)
    rc = est_aipw(Dr, flexible)["ate"]
    sub = rng.random(D.n) < 0.7
    ss = est_aipw(D.take(np.where(sub)[0]), flexible)["ate"]
    return {
        "placebo_treatment": {"mean_effect": float(pl.mean()), "passed": bool(abs(pl.mean()) < tol), "expectation": "effect of a permuted treatment is about 0"},
        "random_common_cause": {"effect": float(rc), "passed": bool(abs(rc - base_ate) < max(0.1 * abs(base_ate), 0.03 * sd_y)), "expectation": "adding pure noise does not move the estimate"},
        "data_subset": {"effect": float(ss), "passed": bool(abs(ss - base_ate) < max(0.35 * abs(base_ate), 0.08 * sd_y)), "expectation": "a 70% subsample gives a similar estimate"},
    }


# ------------------------------------------------------------------ heterogeneous effects (DR-learner with cross-fitting)
def dr_scores(D: Data, flexible=True, folds=3, seed=0) -> np.ndarray:
    m1, m0, e = nuisances(D, flexible, folds, seed)
    return m1 - m0 + D.t * (D.y - m1) / e - (1 - D.t) * (D.y - m0) / (1 - e)


def cate_segments(D: Data, psi: np.ndarray, by: list[str] | None = None, max_auto=3) -> dict:
    raw = D.raw.copy()
    if not by:
        cats = [c for c in raw.columns if not pd.api.types.is_numeric_dtype(raw[c]) and raw[c].nunique() <= 10]
        nums = [c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c]) and raw[c].nunique() > 2]
        bins = [c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c]) and raw[c].nunique() == 2]
        by = (cats + bins + nums)[:max_auto]
    out = []
    for c in by:
        if c not in raw.columns:
            raise AppError(f"Unknown column '{c}'", code="unknown_column")
        s = raw[c]
        g = pd.qcut(s, 4, duplicates="drop").astype(str) if pd.api.types.is_numeric_dtype(s) and s.nunique() > 6 else s.astype(str)
        df = pd.DataFrame({"g": g.values, "psi": psi})
        rows, groups = [], []
        for k, sub in df.groupby("g"):
            if len(sub) < 10:
                continue
            m, se = float(sub.psi.mean()), float(sub.psi.std(ddof=1) / np.sqrt(len(sub)))
            rows.append({"segment": str(k), "n": int(len(sub)), "cate": m, "se": se, "lo": m - 1.96 * se, "hi": m + 1.96 * se})
            groups.append(sub.psi.values)
        het_p = float(stats.f_oneway(*groups)[1]) if len(groups) >= 2 else None
        out.append({"by": c, "segments": rows, "heterogeneity_p": het_p, "heterogeneous": bool(het_p is not None and het_p < 0.05)})
    return {"by_covariate": out, "ate_dr": float(psi.mean()), "ate_dr_se": float(psi.std(ddof=1) / np.sqrt(len(psi))),
            "note": "Segment CATEs are doubly-robust, cross-fitted estimates; segment tests are exploratory (multiple comparisons)."}


def individual_effects(D: Data, flexible=True) -> np.ndarray:
    m1f, m0f = fit_outcome_models(D, flexible)
    return m1f(D.X) - m0f(D.X)


# ------------------------------------------------------------------ difference-in-differences
def did(df: pd.DataFrame, outcome: str, group: str, post: str | None, time: str | None, treat_start=None,
        unit: str | None = None, covariates: list[str] | None = None) -> dict:
    import statsmodels.formula.api as smf
    covariates = covariates or []
    d = df.copy()
    if post is None:
        if time is None or treat_start is None:
            raise AppError("DiD needs either a 'post' column, or 'time' and 'treat_start'", code="bad_did")
        tcol = pd.to_datetime(d[time], errors="coerce") if not pd.api.types.is_numeric_dtype(d[time]) else d[time]
        ts = pd.to_datetime(treat_start) if not pd.api.types.is_numeric_dtype(d[time]) else float(treat_start)
        d["_post"] = (tcol >= ts).astype(int)
    else:
        d["_post"] = binarize(d[post], "Post indicator").astype(int)
    d["_grp"] = binarize(d[group], "Group indicator").astype(int)
    d = d.dropna(subset=[outcome]).copy()
    d["_y"] = d[outcome].astype(float)
    for c in covariates:
        if c not in d.columns:
            raise AppError(f"Unknown column '{c}'", code="unknown_column")
    f = "_y ~ _grp * _post" + "".join(f" + C(Q('{c}'))" if not pd.api.types.is_numeric_dtype(d[c]) else f" + Q('{c}')" for c in covariates)
    if unit:
        d["_u"] = d[unit].astype(str)
        m = smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["_u"])[0]})
    else:
        m = smf.ols(f, d).fit(cov_type="HC1")
    b, se = float(m.params["_grp:_post"]), float(m.bse["_grp:_post"])
    ci = m.conf_int().loc["_grp:_post"].tolist()
    means = d.groupby(["_grp", "_post"])["_y"].mean().unstack()
    res = {"att": b, "se": se, "lo": float(ci[0]), "hi": float(ci[1]), "p": float(m.pvalues["_grp:_post"]), "n": int(len(d)),
           "clustered_by": unit, "means": {"control_pre": float(means.loc[0, 0]), "control_post": float(means.loc[0, 1]),
                                           "treated_pre": float(means.loc[1, 0]), "treated_post": float(means.loc[1, 1])}}
    res["means"]["raw_did"] = (res["means"]["treated_post"] - res["means"]["treated_pre"]) - (res["means"]["control_post"] - res["means"]["control_pre"])
    # parallel-trends diagnostic: do groups trend differently BEFORE treatment? (needs >= 3 pre periods)
    pt = {"tested": False, "note": "Provide a 'time' column with at least 3 pre-treatment periods to test parallel trends."}
    if time is not None:
        pre = d[d["_post"] == 0].copy()
        tn = pd.to_datetime(pre[time], errors="coerce").astype("int64") / 8.64e13 if not pd.api.types.is_numeric_dtype(pre[time]) else pre[time].astype(float)
        pre["_t"] = (tn - tn.min()) / ((tn.max() - tn.min()) or 1)
        if pre["_t"].nunique() >= 3:
            mm = smf.ols("_y ~ _grp * _t", pre).fit(cov_type="HC1")
            p = float(mm.pvalues["_grp:_t"])
            pt = {"tested": True, "pre_trend_difference": float(mm.params["_grp:_t"]), "p_value": p, "passed": bool(p > 0.10),
                  "note": "A small p-value means the groups were already diverging before treatment: DiD is then not credible."}
        full = d.copy()
        full["_period"] = pd.to_datetime(full[time], errors="coerce").dt.to_period("M").astype(str) if not pd.api.types.is_numeric_dtype(full[time]) else full[time].astype(str)
        trend = full.groupby(["_period", "_grp"])["_y"].mean().unstack()
        res["trend"] = [{"period": str(i), "control": _f(r.get(0)), "treated": _f(r.get(1))} for i, r in trend.iterrows()][:60]
    res["parallel_trends"] = pt
    return res


def _f(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


# ------------------------------------------------------------------ instrumental variables (2SLS)
def iv_2sls(df: pd.DataFrame, outcome: str, treatment: str, instruments: list[str], covariates: list[str] | None = None) -> dict:
    covariates = covariates or []
    cols = [outcome, treatment, *instruments, *covariates]
    for c in cols:
        if c not in df.columns:
            raise AppError(f"Unknown column '{c}'", code="unknown_column")
    d = df[cols].dropna()
    if len(d) < 100:
        raise AppError("Need at least 100 complete rows for IV", code="too_few_rows")
    y = d[outcome].astype(float).to_numpy()
    t = d[treatment].astype(float).to_numpy()
    Xc, _ = make_X(d, covariates) if covariates else (np.zeros((len(d), 0)), [])
    Z, _ = make_X(d, instruments)
    n = len(d)
    one = np.ones((n, 1))
    W = np.hstack([one, Xc])                          # exogenous regressors
    Zfull = np.hstack([W, Z])
    # first stage
    g, *_ = np.linalg.lstsq(Zfull, t, rcond=None)
    that = Zfull @ g
    rss_u = float(((t - that) ** 2).sum())
    g0, *_ = np.linalg.lstsq(W, t, rcond=None)
    rss_r = float(((t - W @ g0) ** 2).sum())
    q = Z.shape[1]
    F = ((rss_r - rss_u) / q) / (rss_u / (n - Zfull.shape[1]))
    # second stage with sandwich (robust) variance, residuals use the ACTUAL treatment
    Xh = np.hstack([that[:, None], W])
    Xa = np.hstack([t[:, None], W])
    beta = np.linalg.solve(Xh.T @ Xh, Xh.T @ y)
    u = y - Xa @ beta
    bread = np.linalg.inv(Xh.T @ Xh)
    meat = (Xh * u[:, None] ** 2).T @ Xh
    V = bread @ meat @ bread
    b, se = float(beta[0]), float(np.sqrt(V[0, 0]))
    ols, *_ = np.linalg.lstsq(Xa, y, rcond=None)
    res = {"late": b, "se": se, "lo": b - 1.96 * se, "hi": b + 1.96 * se, "p": float(2 * (1 - stats.norm.cdf(abs(b / se)))),
           "first_stage_F": float(F), "weak_instrument": bool(F < 10), "ols_estimate": float(ols[0]), "n": n,
           "interpretation": "Local average treatment effect for units whose treatment is moved by the instrument (needs monotonicity).",
           "assumptions": {"relevance": {"testable": True, "passed": bool(F >= 10), "detail": f"first-stage F = {F:.1f} (rule of thumb: >= 10)"},
                           "exclusion": {"testable": False, "detail": "The instrument may affect the outcome ONLY through the treatment. Cannot be tested; argue it from domain knowledge."},
                           "independence": {"testable": False, "detail": "The instrument must be as-good-as-randomly assigned."}}}
    if q > 1:
        aux, *_ = np.linalg.lstsq(Zfull, u, rcond=None)
        r2 = 1 - ((u - Zfull @ aux) ** 2).sum() / ((u - u.mean()) ** 2).sum()
        J = n * r2
        res["overid_test"] = {"J": float(J), "p_value": float(1 - stats.chi2.cdf(J, q - 1)), "passed": bool(1 - stats.chi2.cdf(J, q - 1) > 0.05)}
    return res


# ------------------------------------------------------------------ counterfactuals
def counterfactual(D: Data, rows: pd.DataFrame, covariates: list[str], n_boot=40, seed=0, flexible=False) -> dict:
    """Predict Y under do(T=1) and do(T=0) for given covariate rows (with bootstrap intervals), plus an aggregate counterfactual."""
    Xnew, _ = make_X(pd.concat([D.raw, rows[covariates]], ignore_index=True), covariates)
    Xnew = Xnew[D.n:]
    m1f, m0f = fit_outcome_models(D, flexible)
    y1, y0 = m1f(Xnew), m0f(Xnew)
    rng = np.random.default_rng(seed)
    allX, _ = make_X(pd.concat([D.raw, rows[covariates]], ignore_index=True), covariates)
    Dstd = Data(D.t, D.y, allX[:D.n], D.names, D.binary_y, D.raw)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, D.n, D.n)
        Db = Dstd.take(idx)
        if Db.t.sum() < 5 or (1 - Db.t).sum() < 5:
            continue
        a, b = fit_outcome_models(Db, flexible)
        boots.append(np.column_stack([a(allX[D.n:]), b(allX[D.n:])]))
    boots = np.array(boots)
    out = []
    for i in range(len(rows)):
        eff = y1[i] - y0[i]
        item = {"y_if_treated": float(y1[i]), "y_if_untreated": float(y0[i]), "effect": float(eff)}
        if len(boots) >= 10:
            e = boots[:, i, 0] - boots[:, i, 1]
            item["effect_lo"], item["effect_hi"] = float(np.quantile(e, .025)), float(np.quantile(e, .975))
        out.append(item)
    m1a, m0a = fit_outcome_models(D, flexible)
    tr = D.t == 1
    agg = {"treated_observed_mean": float(D.y[tr].mean()), "treated_if_untreated_mean": float(m0a(D.X[tr]).mean())}
    agg["avoided_or_added"] = agg["treated_observed_mean"] - agg["treated_if_untreated_mean"]
    agg["interpretation"] = ("Among units that WERE treated, the outcome would have averaged "
                             f"{agg['treated_if_untreated_mean']:.4g} without treatment (model-based, assumes no unmeasured confounding).")
    return {"rows": out, "aggregate": agg}
