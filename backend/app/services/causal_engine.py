"""Orchestration for causal analyses: variable suggestions, DAG validation, full analysis, hypothesis ranking."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:
    sys.path.append(_ROOT)
from causalmind.graph import CausalGraph  # noqa: E402  (the core library in this repo)

from ..core.errors import AppError
from . import causal_methods as cm
from .eda import PALETTE, fig_json
from .profiling import semantic_type

OUTCOME_HINTS = ("churn", "outcome", "target", "converted", "conversion", "revenue", "retained", "default", "fraud", "purchase", "sales")


def _assoc(a: pd.Series, b: pd.Series) -> float:
    d = pd.concat([a, b], axis=1).dropna()
    if len(d) < 30:
        return 0.0
    x, y = d.iloc[:, 0], d.iloc[:, 1]
    xn, yn = pd.api.types.is_numeric_dtype(x), pd.api.types.is_numeric_dtype(y)
    if xn and yn:
        return abs(float(np.corrcoef(x, y)[0, 1])) if x.std() > 0 and y.std() > 0 else 0.0
    if xn != yn:
        num, cat = (x, y) if xn else (y, x)
        if num.std() == 0:
            return 0.0
        ss_t = ((num - num.mean()) ** 2).sum()
        ss_b = sum(len(g) * (g.mean() - num.mean()) ** 2 for _, g in num.groupby(cat))
        return float(np.sqrt(ss_b / ss_t)) if ss_t else 0.0
    ct = pd.crosstab(x, y)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    return float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))))


def suggest_variables(df: pd.DataFrame, treatment: str | None = None, outcome: str | None = None, min_assoc=0.05) -> dict:
    types = {c: semantic_type(df[c]) for c in df.columns}
    treatments = [c for c in df.columns if types[c] in ("binary", "boolean") and c != outcome]
    outs = [c for c in df.columns if types[c] in ("binary", "integer", "float") and c != treatment]
    outs.sort(key=lambda c: (not any(h in c.lower() for h in OUTCOME_HINTS), c))
    res = {"treatment_candidates": treatments, "outcome_candidates": outs[:15], "confounders": [], "notes": []}
    if treatment and outcome:
        for c in df.columns:
            if c in (treatment, outcome) or types[c] in ("id", "text"):
                continue
            at, ay = _assoc(df[c], df[treatment]), _assoc(df[c], df[outcome])
            if at >= min_assoc and ay >= min_assoc:
                res["confounders"].append({"column": c, "assoc_treatment": at, "assoc_outcome": ay, "score": min(at, ay)})
        res["confounders"].sort(key=lambda r: -r["score"])
        res["notes"] = ["These are STATISTICAL suggestions: columns associated with both treatment and outcome.",
                        "Confirm each one is measured BEFORE the treatment. A variable the treatment causes (a mediator) or that both cause (a collider) must NOT be adjusted for.",
                        "Variables associated with only the outcome can still be included to improve precision."]
        dts = [c for c in df.columns if types[c] == "datetime"]
        if dts:
            res["notes"].append(f"Datetime columns present ({', '.join(dts)}): use them to check what happened before vs after treatment.")
    return res


def build_graph(treatment: str, outcome: str, covariates: list[str], edges: list | None = None, columns: list[str] | None = None,
                latent: list[str] | None = None) -> dict:
    """`latent` names variables that exist in the causal story but are NOT measured (they may appear in edges). Any other
    node missing from the data is an error, so typos are caught."""
    cols = set(columns or [])
    latent = set(latent or [])
    if edges:
        for e in edges:
            if not (isinstance(e, (list, tuple)) and len(e) == 2):
                raise AppError("Each edge must be a [from, to] pair", code="bad_graph")
            if e[0] == e[1]:
                raise AppError(f"Self-loop on '{e[0]}'", code="bad_graph")
            for n in e:
                if cols and n not in cols and n not in latent:
                    raise AppError(f"Edge refers to unknown column '{n}'", code="unknown_column")
        edge_list = [tuple(e) for e in edges]
        user_defined = True
    else:
        edge_list = [(c, treatment) for c in covariates] + [(c, outcome) for c in covariates] + [(treatment, outcome)]
        user_defined = False
    g = CausalGraph(edge_list)
    # acyclicity (Kahn)
    indeg = {n: len(g.parents(n)) for n in g.nodes}
    queue, order = [n for n, d in indeg.items() if d == 0], []
    while queue:
        n = queue.pop()
        order.append(n)
        for c in g.children(n):
            indeg[c] -= 1
            if indeg[c] == 0:
                queue.append(c)
    if len(order) != len(g.nodes):
        raise AppError("The graph contains a cycle; a causal DAG must be acyclic", code="cyclic_graph")
    if treatment not in g.nodes or outcome not in g.nodes:
        raise AppError("Treatment and outcome must appear in the graph", code="bad_graph")
    warnings, observed = [], (set(cols) - latent) if cols else (g.nodes - latent)
    if latent:
        warnings.append(f"Latent (unmeasured) variables declared: {sorted(latent)}.")
    desc = g.descendants(treatment)
    bad_controls = sorted(set(covariates) & desc)
    if bad_controls:
        warnings.append(f"{bad_controls} are caused by the treatment (post-treatment variables); adjusting for them would bias the effect, so they are excluded.")
    unobserved_parents = sorted(p for p in g.parents(treatment) if p not in observed)
    adj = None
    try:
        adj = g.adjustment_set(treatment, outcome, observed)
        valid = g.is_valid_backdoor(treatment, outcome, adj)
    except ValueError as e:
        valid = False
        warnings.append(str(e))
    if not valid:
        adj = g.minimal_adjustment_set(treatment, outcome, observed)
        valid = adj is not None
        if valid:
            warnings.append("Used the minimal valid backdoor set found in the graph.")
    if user_defined and not valid:
        warnings.append("No valid backdoor adjustment set exists with the observed variables: the effect is NOT identified by adjustment alone.")
    depth = {}
    for n in order[::-1] if False else order:
        depth[n] = 0 if not g.parents(n) else 1 + max(depth[p] for p in g.parents(n))
    by_depth: dict = {}
    for n, d in depth.items():
        by_depth.setdefault(d, []).append(n)
    nodes = []
    for d, ns in by_depth.items():
        for i, n in enumerate(sorted(ns)):
            role = "treatment" if n == treatment else "outcome" if n == outcome else "adjusted" if adj and n in adj else "other"
            nodes.append({"id": n, "x": d, "y": (i + 1) / (len(ns) + 1), "role": role})
    return {"nodes": nodes, "edges": [list(e) for e in g.edges()], "adjustment_set": adj or [], "identified": bool(valid),
            "descendants_of_treatment": sorted(desc), "excluded_post_treatment": bad_controls, "warnings": warnings,
            "default_graph": not user_defined, "dot": g.to_dot()}


def _forest_fig(rows):
    labels = [r["label"] for r in rows][::-1]
    pts = [r["ate"]["point"] for r in rows][::-1]
    err_lo = [r["ate"]["point"] - (r["ate"]["lo"] if r["ate"]["lo"] is not None else r["ate"]["point"]) for r in rows][::-1]
    err_hi = [(r["ate"]["hi"] if r["ate"]["hi"] is not None else r["ate"]["point"]) - r["ate"]["point"] for r in rows][::-1]
    f = go.Figure(go.Scatter(x=pts, y=labels, mode="markers", marker=dict(size=9, color=PALETTE[0]),
                             error_x=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, color=PALETTE[0], thickness=2)))
    f.add_vline(x=0, line_dash="dot", line_color="#888")
    return fig_json(f.update_layout(title="Average treatment effect by method (95% bootstrap CI)", height=120 + 52 * len(rows), xaxis_title="effect"))


def analyze(df: pd.DataFrame, cfg: dict) -> dict:
    treatment, outcome = cfg.get("treatment"), cfg.get("outcome")
    if not treatment or not outcome:
        raise AppError("'treatment' and 'outcome' are required", code="missing_fields")
    covs = [c for c in cfg.get("covariates", []) if c not in (treatment, outcome)]
    graph = build_graph(treatment, outcome, covs, cfg.get("edges"), list(df.columns), cfg.get("latent"))
    if cfg.get("edges"):
        covs = [c for c in graph["adjustment_set"] if c in df.columns]
    else:
        covs = [c for c in covs if c not in graph["excluded_post_treatment"]]
    flexible = bool(cfg.get("flexible", False))
    methods = cfg.get("methods") or ["naive", "regression_adjustment", "ipw", "aipw", "matching", "stratification"]
    bad = [m for m in methods if m not in cm.METHODS]
    if bad:
        raise AppError(f"Unknown methods {bad}. Options: {sorted(cm.METHODS)}", code="unknown_method")
    n_boot = int(min(max(cfg.get("n_boot", 100), 0), 300))
    D = cm.prepare(df, treatment, outcome, covs)
    if D.n > 60000:                                   # bound runtime: bootstrap on a random subsample of rows
        n_boot = min(n_boot, 40)
    out = {"treatment": treatment, "outcome": outcome, "covariates": covs, "n": D.n, "n_treated": int(D.t.sum()),
           "n_control": int((1 - D.t).sum()), "outcome_type": "binary" if D.binary_y else "continuous", "graph": graph,
           "estimand_note": "ATE = average effect for everyone; ATT = average effect for those actually treated. Binary outcome: difference in probability."}
    reps = cm.bootstrap(D, methods, n_boot=n_boot, seed=int(cfg.get("seed", 0)), flexible=flexible) if n_boot >= 10 else {m: {"ate": np.array([]), "att": np.array([])} for m in methods}
    rows = []
    for m in methods:
        r = cm.METHODS[m](D, flexible=flexible)
        row = {"method": m, "label": cm.LABELS[m], "ate": cm.interval(r["ate"], reps[m]["ate"]), "att": cm.interval(r["att"], reps[m]["att"])}
        for k in ("n_matched_treated", "n_dropped_treated"):
            if k in r:
                row[k] = r[k]
        rows.append(row)
    out["methods"] = rows
    adj_rows = [r for r in rows if r["method"] != "naive"]
    primary = next((r for r in adj_rows if r["method"] == "aipw"), adj_rows[0] if adj_rows else rows[0])
    out["primary_method"] = primary["method"]
    # method comparison
    pts = np.array([r["ate"]["point"] for r in adj_rows]) if adj_rows else np.array([])
    ses = [r["ate"]["se"] for r in adj_rows if r["ate"]["se"]]
    spread = float(pts.max() - pts.min()) if len(pts) else 0.0
    med_se = float(np.median(ses)) if ses else 0.0
    signs_agree = bool(len(pts) == 0 or (pts > 0).all() or (pts < 0).all())
    # Disagreement must exceed BOTH sampling error and a practical floor (10% of the effect), otherwise huge samples flag trivial gaps.
    tol = max(2 * med_se, 0.10 * abs(primary["ate"]["point"]))
    centre = float(np.median(pts)) if len(pts) else 0.0
    outliers = [r["method"] for r in adj_rows if abs(r["ate"]["point"] - centre) > tol]
    agree = bool(signs_agree and spread <= tol)
    out["comparison"] = {"spread": spread, "median_se": med_se or None, "tolerance": tol, "sign_agreement": signs_agree, "outlier_methods": outliers,
                         "naive_vs_adjusted_gap": float(rows[0]["ate"]["point"] - primary["ate"]["point"]) if rows[0]["method"] == "naive" else None,
                         "agree": agree,
                         "message": ("Adjusted methods agree on direction and size." if agree else
                                     "Adjusted methods differ by more than sampling error and 10% of the effect"
                                     + (f" (outliers: {', '.join(outliers)})" if outliers else "")
                                     + ": suspect model misspecification or poor overlap; do not rely on a single number.")}
    # diagnostics
    ov = cm.overlap(D, flexible)
    e = ov.pop("propensity")
    bal = cm.balance(D, e)
    out["overlap"] = ov
    out["balance"] = {"table": bal[:25], "max_abs_smd_before": float(max((abs(b["smd_before"]) for b in bal), default=0)),
                      "max_abs_smd_after": float(max((abs(b["smd_after"]) for b in bal), default=0)),
                      "balanced": bool(max((abs(b["smd_after"]) for b in bal), default=0) < 0.1)}
    out["sensitivity"] = cm.sensitivity(D, primary["ate"], primary["att"]["point"])
    out["refutations"] = cm.refute(D, primary["ate"]["point"], seed=int(cfg.get("seed", 0)), flexible=flexible)
    # CATE
    if cfg.get("cate", True) and D.X.shape[1]:
        psi = cm.dr_scores(D, flexible=True, folds=3)
        out["cate"] = cm.cate_segments(D, psi, cfg.get("cate_by"))
    # assumptions register (testable ones evaluated automatically)
    ass = [
        {"id": "unconfoundedness", "name": "No unmeasured confounding", "testable": False, "status": "assumed",
         "evidence": f"E-value {out['sensitivity'].get('e_value_point', 0):.2f}: a hidden confounder would need at least this risk-ratio association with both treatment and outcome to explain the effect away."},
        {"id": "overlap", "name": "Overlap (positivity)", "testable": True, "status": "supported" if ov["ok"] else "violated",
         "evidence": f"{ov['share_outside_05_95']:.1%} of units have propensity outside [0.05, 0.95]"},
        {"id": "balance", "name": "Covariate balance after weighting", "testable": True, "status": "supported" if out["balance"]["balanced"] else "violated",
         "evidence": f"max |SMD| {out['balance']['max_abs_smd_before']:.2f} before, {out['balance']['max_abs_smd_after']:.2f} after weighting"},
        {"id": "specification", "name": "Estimate is not an artefact of one model", "testable": True, "status": "supported" if out["comparison"]["agree"] else "violated",
         "evidence": out["comparison"]["message"]},
        {"id": "sutva", "name": "No interference between units; well-defined treatment", "testable": False, "status": "assumed",
         "evidence": "Cannot be tested from data. Check that one customer's treatment does not change another's outcome."},
        {"id": "temporal", "name": "Covariates are measured before treatment", "testable": False, "status": "assumed",
         "evidence": "; ".join(graph["warnings"]) or "No post-treatment variables detected from the graph (graph-based check only)."},
        {"id": "refutation", "name": "Passes placebo / noise / subset refutation", "testable": True,
         "status": "supported" if all(v["passed"] for v in out["refutations"].values()) else "violated",
         "evidence": ", ".join(f"{k}: {'pass' if v['passed'] else 'FAIL'}" for k, v in out["refutations"].items())},
    ]
    out["assumptions"] = ass
    # verdict
    lo, hi = primary["ate"]["lo"], primary["ate"]["hi"]
    sig = lo is not None and (lo > 0 or hi < 0)
    failed = [a["name"] for a in ass if a["status"] == "violated"]
    out["verdict"] = {"significant": bool(sig), "effect": primary["ate"]["point"], "ci": [lo, hi], "failed_checks": failed,
                      "confidence": "low" if failed else ("moderate" if sig else "inconclusive"),
                      "statement": (f"Estimated effect of {treatment} on {outcome}: {primary['ate']['point']:+.4g}"
                                    + (f" (95% CI {lo:+.4g} to {hi:+.4g})" if lo is not None else "")
                                    + (f". Caution: failed checks: {', '.join(failed)}." if failed else ".")
                                    + " This is conditional on the assumptions above; confirm with an experiment before committing resources.")}
    out["figures"] = {"forest": _forest_fig(rows)}
    pf = go.Figure()
    pf.add_trace(go.Histogram(x=e[D.t == 1], name="treated", opacity=.6, nbinsx=30, marker_color=PALETTE[1]))
    pf.add_trace(go.Histogram(x=e[D.t == 0], name="control", opacity=.6, nbinsx=30, marker_color=PALETTE[0]))
    out["figures"]["propensity"] = fig_json(pf.update_layout(barmode="overlay", title="Propensity score overlap", xaxis_title="P(treated | covariates)"))
    # optional quasi-experimental designs
    if cfg.get("did"):
        out["did"] = cm.did(df, outcome=cfg["did"].get("outcome", outcome), group=cfg["did"]["group"], post=cfg["did"].get("post"),
                            time=cfg["did"].get("time"), treat_start=cfg["did"].get("treat_start"), unit=cfg["did"].get("unit"),
                            covariates=cfg["did"].get("covariates"))
    if cfg.get("iv"):
        out["iv"] = cm.iv_2sls(df, outcome, treatment, cfg["iv"]["instruments"], cfg["iv"].get("covariates", covs))
    return out


def rank_hypotheses(df: pd.DataFrame, outcome: str, candidates: list[str], covariates: list[str], min_effect: float | None = None,
                    n_boot: int = 60, seed: int = 0, adjust_for_other_candidates: bool = False) -> dict:
    """Compete several candidate causes of the same outcome: raw gap vs adjusted effect, with verdicts."""
    if len(candidates) < 1:
        raise AppError("Provide at least one candidate cause", code="missing_fields")
    res = []
    y = pd.to_numeric(df[outcome], errors="coerce")
    min_effect = min_effect if min_effect is not None else (0.015 if set(y.dropna().unique()) <= {0, 1} else 0.1 * float(y.std()))
    for i, t in enumerate(candidates):
        covs = [c for c in covariates if c != t and c not in candidates]
        if adjust_for_other_candidates:
            covs += [c for c in candidates if c != t]
        D = cm.prepare(df, t, outcome, covs)
        point = cm.est_aipw(D)["ate"]
        naive = cm.est_naive(D)["ate"]
        reps = cm.bootstrap(D, ["aipw"], n_boot=n_boot, seed=seed + i)["aipw"]["ate"]
        iv = cm.interval(point, reps)
        sens = cm.sensitivity(D, iv, cm.est_aipw(D)["att"])
        ref = cm.refute(D, point, seed=seed + i)
        sig = iv["lo"] is not None and (iv["lo"] > 0 or iv["hi"] < 0)
        failed = [k for k, v in ref.items() if not v["passed"]]
        if not sig:
            verdict = "REJECTED" if abs(naive) > min_effect else "NO EVIDENCE"
            why = (f"Raw gap {naive:+.3g} shrinks to {point:+.3g} (CI {iv['lo']:+.3g} to {iv['hi']:+.3g}) after adjustment: the association is explained by other variables."
                   if verdict == "REJECTED" else "No raw association and no adjusted effect.")
        elif failed:
            verdict, why = "FRAGILE", f"Effect looks real but failed: {', '.join(failed)}."
        elif abs(point) < min_effect:
            verdict, why = "MINOR", f"Detectable ({point:+.3g}) but below the materiality threshold {min_effect:.3g}."
        else:
            verdict, why = "SUPPORTED", f"Adjusted effect {point:+.3g} (CI {iv['lo']:+.3g} to {iv['hi']:+.3g}); E-value {sens.get('e_value_point', 0):.2f}. Observational: confirm by experiment."
        res.append({"candidate": t, "raw_gap": float(naive), "adjusted": iv, "verdict": verdict, "rationale": why,
                    "e_value": sens.get("e_value_point"), "refutations": {k: v["passed"] for k, v in ref.items()}, "adjusted_for": covs})
    order = {"SUPPORTED": 0, "FRAGILE": 1, "MINOR": 2, "REJECTED": 3, "NO EVIDENCE": 4}
    res.sort(key=lambda r: (order[r["verdict"]], -abs(r["adjusted"]["point"])))
    return {"outcome": outcome, "min_effect": min_effect, "hypotheses": res}
