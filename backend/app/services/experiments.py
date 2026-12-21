"""A/B testing statistics, intervention economics, predicted-vs-observed updating and what-if simulation."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy import stats

_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:
    sys.path.append(_ROOT)
from causalmind import planner as pl  # noqa: E402  (core library: break-even, EVPI, power)

from ..core.errors import AppError


# ---------------------------------------------------------------- design
def sample_size_binary(p0: float, mde: float, alpha=0.05, power=0.8, arms=2, relative=False, ratio=1.0) -> dict:
    """Per-arm n to detect an absolute (or relative) change from baseline p0, two-sided, Bonferroni for >2 arms."""
    if not 0 < p0 < 1:
        raise AppError("Baseline rate must be between 0 and 1", code="bad_input")
    delta = p0 * mde if relative else mde
    p1 = p0 + delta
    if not 0 < p1 < 1 or delta == 0:
        raise AppError("Baseline + effect must stay within (0,1) and be non-zero", code="bad_input")
    comparisons = max(arms - 1, 1)
    a = alpha / comparisons
    za, zb = stats.norm.ppf(1 - a / 2), stats.norm.ppf(power)
    pbar = (p0 + ratio * p1) / (1 + ratio)
    n_ctrl = ((za * np.sqrt((1 + 1 / ratio) * pbar * (1 - pbar)) + zb * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1) / ratio)) ** 2) / delta ** 2
    n = int(np.ceil(n_ctrl))
    return {"n_per_control": n, "n_per_treatment": int(np.ceil(n * ratio)), "total": int(np.ceil(n + n * ratio * comparisons)),
            "baseline": p0, "treated_rate": p1, "absolute_effect": delta, "alpha": alpha, "alpha_per_comparison": a, "power": power, "arms": arms}


def sample_size_continuous(sd: float, mde: float, alpha=0.05, power=0.8, arms=2, ratio=1.0) -> dict:
    if sd <= 0 or mde == 0:
        raise AppError("sd must be positive and the effect non-zero", code="bad_input")
    comparisons = max(arms - 1, 1)
    a = alpha / comparisons
    za, zb = stats.norm.ppf(1 - a / 2), stats.norm.ppf(power)
    n_ctrl = (1 + 1 / ratio) * ((za + zb) * sd / mde) ** 2
    n = int(np.ceil(n_ctrl))
    return {"n_per_control": n, "n_per_treatment": int(np.ceil(n * ratio)), "total": int(np.ceil(n + n * ratio * comparisons)),
            "sd": sd, "absolute_effect": mde, "alpha": alpha, "alpha_per_comparison": a, "power": power, "arms": arms}


def assign(unit_id: str, experiment_id: int, groups: list[dict]) -> str:
    """Deterministic, stable assignment: the same unit always lands in the same group; groups are salted per experiment."""
    h = int(hashlib.sha256(f"{experiment_id}:{unit_id}".encode()).hexdigest()[:12], 16) / 16 ** 12
    total = sum(g["weight"] for g in groups)
    acc = 0.0
    for g in groups:
        acc += g["weight"] / total
        if h < acc:
            return g["name"]
    return groups[-1]["name"]


def validate_groups(groups: list[dict]) -> list[dict]:
    if not isinstance(groups, list) or len(groups) < 2 or len(groups) > 6:
        raise AppError("An experiment needs 2 to 6 groups", code="bad_groups")
    names = [g.get("name") for g in groups]
    if any(not n or not isinstance(n, str) for n in names) or len(set(names)) != len(names):
        raise AppError("Group names must be unique non-empty strings", code="bad_groups")
    out = [{"name": g["name"], "weight": float(g.get("weight", 1)), "is_control": bool(g.get("is_control", i == 0))} for i, g in enumerate(groups)]
    if any(g["weight"] <= 0 for g in out):
        raise AppError("Group weights must be positive", code="bad_groups")
    if sum(g["is_control"] for g in out) != 1:
        raise AppError("Exactly one group must be the control", code="bad_groups")
    return out


# ---------------------------------------------------------------- analysis
def _holm(ps: list[float]) -> list[float]:
    m = len(ps)
    order = np.argsort(ps)
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def analyse(metric_type: str, groups: list[dict], obs: list[dict], alpha=0.05, planned_n_per_group: int | None = None) -> dict:
    """obs: aggregated rows per group. binary: {n, successes}; continuous: {n, sum, sum_sq}."""
    agg: dict = {}
    for o in obs:
        a = agg.setdefault(o["group"], {"n": 0, "successes": 0, "sum": 0.0, "sum_sq": 0.0})
        a["n"] += int(o.get("n", 0))
        a["successes"] += int(o.get("successes", 0))
        a["sum"] += float(o.get("sum", 0.0))
        a["sum_sq"] += float(o.get("sum_sq", 0.0))
    control = next(g["name"] for g in groups if g["is_control"])
    if agg.get(control, {}).get("n", 0) < 2:
        raise AppError("The control group needs at least 2 observations", code="insufficient_data")
    stat = {}
    for g in groups:
        a = agg.get(g["name"], {"n": 0, "successes": 0, "sum": 0.0, "sum_sq": 0.0})
        n = a["n"]
        if metric_type == "binary":
            mean = a["successes"] / n if n else float("nan")
            var = mean * (1 - mean) if n else float("nan")
        else:
            mean = a["sum"] / n if n else float("nan")
            var = (a["sum_sq"] - n * mean ** 2) / (n - 1) if n > 1 else float("nan")
        stat[g["name"]] = {"n": n, "mean": mean, "var": var, "successes": a["successes"]}
    comps, pvals = [], []
    c = stat[control]
    for g in groups:
        if g["is_control"] or stat[g["name"]]["n"] < 2:
            continue
        t = stat[g["name"]]
        diff = t["mean"] - c["mean"]
        if metric_type == "binary":                              # two-proportion z-test (pooled), Wald CI (unpooled)
            pp = (t["successes"] + c["successes"]) / (t["n"] + c["n"])
            se0 = np.sqrt(pp * (1 - pp) * (1 / t["n"] + 1 / c["n"]))
            z = diff / se0 if se0 > 0 else 0.0
            p = float(2 * (1 - stats.norm.cdf(abs(z))))
            se = np.sqrt(t["mean"] * (1 - t["mean"]) / t["n"] + c["mean"] * (1 - c["mean"]) / c["n"])
            test = "two-proportion z-test"
        else:                                                      # Welch t-test
            se = np.sqrt(t["var"] / t["n"] + c["var"] / c["n"])
            tstat = diff / se if se > 0 else 0.0
            dof = se ** 4 / ((t["var"] / t["n"]) ** 2 / (t["n"] - 1) + (c["var"] / c["n"]) ** 2 / (c["n"] - 1)) if se > 0 else 1
            p = float(2 * (1 - stats.t.cdf(abs(tstat), dof)))
            test = "Welch t-test"
        crit = stats.norm.ppf(1 - alpha / 2)
        comps.append({"group": g["name"], "control": control, "n_treatment": t["n"], "n_control": c["n"], "mean_treatment": float(t["mean"]),
                      "mean_control": float(c["mean"]), "difference": float(diff), "relative_lift": float(diff / c["mean"]) if c["mean"] else None,
                      "se": float(se), "ci_lo": float(diff - crit * se), "ci_hi": float(diff + crit * se), "p_value": p, "test": test})
        pvals.append(p)
    if len(comps) > 1:
        adj = _holm(pvals)
        for cm_, pa in zip(comps, adj):
            cm_["p_value_holm"] = float(pa)
    for cm_ in comps:
        pv = cm_.get("p_value_holm", cm_["p_value"])
        cm_["significant"] = bool(pv < alpha)
    # sample-ratio mismatch (randomisation integrity)
    total_n = sum(s["n"] for s in stat.values())
    wsum = sum(g["weight"] for g in groups)
    srm = None
    if total_n >= 100:
        exp = [total_n * g["weight"] / wsum for g in groups]
        chi2 = sum((stat[g["name"]]["n"] - e) ** 2 / e for g, e in zip(groups, exp))
        p = float(1 - stats.chi2.cdf(chi2, len(groups) - 1))
        srm = {"p_value": p, "mismatch": bool(p < 0.001),
               "message": "Group sizes deviate from the planned split (p<0.001): assignment or logging is broken; do not trust the result." if p < 0.001
               else "Group sizes match the planned split."}
    warnings = []
    if planned_n_per_group and min(s["n"] for s in stat.values()) < planned_n_per_group:
        warnings.append(f"Fewer than the planned {planned_n_per_group} units per group: a fixed-horizon test must not be stopped early because of a "
                        "significant-looking p-value (peeking inflates false positives).")
    return {"groups": {k: {kk: (None if isinstance(vv, float) and np.isnan(vv) else vv) for kk, vv in v.items()} for k, v in stat.items()},
            "comparisons": comps, "srm": srm, "warnings": warnings, "alpha": alpha}


# ---------------------------------------------------------------- intervention economics & belief updating
def to_planner(iv) -> "pl.Intervention":
    return pl.Intervention(iv.treatment, iv.name, iv.description or "", float(iv.cost_per_unit), float(iv.efficacy))


def economics(iv, effect: float | None = None) -> dict:
    """Break-even effect, net value per unit and (if prior known) value of information."""
    P = to_planner(iv)
    ltv = float(iv.value_per_outcome or 0)
    if ltv <= 0 or P.efficacy <= 0:
        raise AppError("value_per_outcome and efficacy must be positive to compute economics", code="bad_input")
    be = pl.breakeven(P, ltv)
    out = {"breakeven_effect": be, "cost_per_unit": P.cost_per_exposed, "efficacy": P.efficacy, "value_per_outcome": ltv}
    e = effect if effect is not None else iv.predicted_effect
    if e is not None:
        out["net_per_unit_at_estimate"] = pl.net_per_exposed(P, e, ltv)
    if iv.predicted_effect is not None and iv.predicted_sd:
        out["p_worthwhile"] = pl.prob_worthwhile(iv.predicted_effect, iv.predicted_sd, be)
        out["evpi_per_unit"] = pl.evpi_per_exposed(iv.predicted_effect, iv.predicted_sd, P, ltv)
    return out


def update_belief(prior_mean: float, prior_sd: float, obs_effect: float, obs_se: float, breakeven: float, go_threshold=0.5) -> dict:
    """Normal-normal update; GO when P(effect > break-even) >= threshold (0.5 = risk-neutral)."""
    w0, w1 = 1 / prior_sd ** 2, 1 / obs_se ** 2
    pm = (w0 * prior_mean + w1 * obs_effect) / (w0 + w1)
    psd = float(np.sqrt(1 / (w0 + w1)))
    p = pl.prob_worthwhile(pm, psd, breakeven)
    z = (obs_effect - prior_mean) / float(np.hypot(prior_sd, obs_se))
    return {"prior_mean": prior_mean, "prior_sd": prior_sd, "observed": obs_effect, "observed_se": obs_se, "posterior_mean": float(pm),
            "posterior_sd": psd, "p_worthwhile": float(p), "decision": "GO" if p >= go_threshold else "NO-GO",
            "surprise_z": float(z), "prediction_held": bool(abs(z) < 1.96),
            "message": ("The experiment is consistent with the prediction." if abs(z) < 1.96
                        else f"The observed effect differs from the prediction by {abs(z):.1f} standard errors: the observational estimate was "
                             + ("too high (likely residual confounding)." if z < 0 else "too low."))}


# ---------------------------------------------------------------- what-if (causal, with uncertainty)
def whatif(effect: float, se: float, population: int, exposed_share: float, efficacy: float, cost_per_unit: float, value_per_outcome: float,
           baseline_rate: float | None = None, draws: int = 20000, seed: int = 0, higher_is_worse: bool = True) -> dict:
    """Monte Carlo over the uncertainty in the causal effect.

    effect = causal effect of the exposure ON the outcome (e.g. +0.04 churn probability when exposed).
    Removing the exposure for `efficacy` of the exposed avoids effect*efficacy outcomes per exposed unit."""
    if population <= 0 or not 0 <= exposed_share <= 1 or not 0 <= efficacy <= 1:
        raise AppError("population > 0, exposed_share and efficacy within [0,1]", code="bad_input")
    rng = np.random.default_rng(seed)
    tau = rng.normal(effect, max(se, 1e-12), draws)
    exposed = population * exposed_share
    avoided = tau * efficacy * exposed * (1 if higher_is_worse else -1)
    cost = cost_per_unit * exposed
    net = avoided * value_per_outcome - cost
    q = lambda a: [float(x) for x in np.quantile(a, [0.05, 0.5, 0.95])]
    res = {"exposed_units": float(exposed), "cost": float(cost), "avoided_outcomes": {"p5_p50_p95": q(avoided), "mean": float(avoided.mean())},
           "net_value": {"p5_p50_p95": q(net), "mean": float(net.mean())}, "p_positive_roi": float((net > 0).mean()),
           "breakeven_effect": float(cost_per_unit / (efficacy * value_per_outcome)) if efficacy * value_per_outcome > 0 else None}
    if baseline_rate is not None and population:
        res["rate_change"] = {"baseline": baseline_rate, "expected_after": float(baseline_rate - avoided.mean() / population)}
    return res
