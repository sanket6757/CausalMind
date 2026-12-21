"""Hypothesis engine: turn 'churn went up' into competing, scored causal explanations."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import estimators as est
from .graph import CausalGraph

LABELS = {
    "price_increase": "Price increase",
    "late_delivery": "Late delivery",
    "product_defect": "Product defect",
    "slow_support": "Slow support response",
}


@dataclass
class Hypothesis:
    treatment: str
    label: str
    adjustment_set: list
    prevalence: float
    naive: float
    regression: float
    aipw: float
    ci_lo: float
    ci_hi: float
    se: float
    p_value: float
    baseline_risk: float          # churn risk the exposed would have had unexposed
    e_value: float
    refutations: dict = field(default_factory=dict)
    verdict: str = ""
    rationale: str = ""

    def to_dict(self):
        return asdict(self)


MIN_EFFECT = 0.015  # materiality threshold: smaller effects are labelled MINOR (configurable)


def _verdict(h: Hypothesis, min_effect: float = MIN_EFFECT):
    sig = h.ci_lo > 0 or h.ci_hi < 0
    refuted = [k for k, v in h.refutations.items() if not v["passed"]]
    gap = h.naive - h.aipw
    if not sig:
        if abs(h.naive) > 0.01:
            return ("REJECTED",
                    f"Raw gap of {h.naive:+.1%} shrinks to {h.aipw:+.1%} (95% CI {h.ci_lo:+.1%} to "
                    f"{h.ci_hi:+.1%}) after adjusting for {', '.join(h.adjustment_set)}. "
                    "The association is explained by other variables, so this is a spurious driver.")
        return ("NO EVIDENCE", "No association and no adjusted effect.")
    if refuted:
        return ("FRAGILE", f"Effect looks real but failed refutation checks: {', '.join(refuted)}.")
    if abs(h.aipw) < min_effect:
        return ("MINOR",
                f"Statistically detectable ({h.aipw:+.1%}, CI {h.ci_lo:+.1%} to {h.ci_hi:+.1%}) but below the "
                f"{min_effect:.1%} materiality threshold, and within the range that residual confounding or "
                "model misspecification could produce. Low priority; verify only if cheap.")
    txt = (f"Adjusted effect {h.aipw:+.1%} (95% CI {h.ci_lo:+.1%} to {h.ci_hi:+.1%}); "
           f"an unmeasured confounder would need risk-ratio >= {h.e_value:.1f} with both exposure "
           "and churn to erase it.")
    if abs(gap) > 0.01:
        txt += f" Adjustment moved the estimate by {-gap:+.1%} versus the raw gap."
    return ("SUPPORTED", txt + " Observational only: confirm with an experiment before large spend.")


def evaluate_hypotheses(df: pd.DataFrame, graph: CausalGraph, treatments, outcome="churned",
                        observed=None, n_boot=60, seed=0,
                        min_effect: float = MIN_EFFECT) -> list[Hypothesis]:
    out = []
    for i, t in enumerate(treatments):
        adjust = graph.adjustment_set(t, outcome, observed)
        e = est.estimate_att(df, t, outcome, adjust)
        reps = est.bootstrap_att(df, t, outcome, adjust, n_boot=n_boot, seed=seed + i)
        s = est.summarize(e.aipw, reps)
        base = float(df.loc[df[t] == 1, outcome].mean() - e.aipw)
        base = max(base, 1e-3)
        ev = est.e_value(est.risk_ratio_from_rd(abs(e.aipw), base)) if s["lo"] > 0 or s["hi"] < 0 else 1.0
        h = Hypothesis(
            treatment=t, label=LABELS.get(t, t), adjustment_set=adjust,
            prevalence=float(df[t].mean()), naive=e.naive, regression=e.regression, aipw=e.aipw,
            ci_lo=s["lo"], ci_hi=s["hi"], se=s["se"], p_value=s["p"], baseline_risk=base, e_value=ev,
        )
        pm, psd, ppass = est.placebo_refutation(df, t, outcome, adjust, seed=seed + 10 + i)
        rv, rpass = est.random_common_cause_refutation(df, t, outcome, adjust, e.aipw, seed=seed + 20 + i)
        sv, spass = est.subset_refutation(df, t, outcome, adjust, e.aipw, seed=seed + 30 + i)
        h.refutations = {
            "placebo_treatment": {"value": pm, "passed": ppass},
            "random_common_cause": {"value": rv, "passed": rpass},
            "data_subset": {"value": sv, "passed": spass},
        }
        h.verdict, h.rationale = _verdict(h, min_effect)
        out.append(h)
    return out


def decompose_rise(df: pd.DataFrame, hyps, pre_months, post_months, outcome="churned"):
    """Attribute the change in churn between two periods to each hypothesis.

    contribution_t = ATT_t x (prevalence_post - prevalence_pre). Whatever is left
    (seasonality, drift in the customer mix, noise) is reported as 'unexplained'.
    """
    pre = df[df.month.isin(pre_months)]
    post = df[df.month.isin(post_months)]
    rise = float(post[outcome].mean() - pre[outcome].mean())
    rows = []
    for h in hyps:
        dprev = float(post[h.treatment].mean() - pre[h.treatment].mean())
        rows.append({
            "treatment": h.treatment, "label": h.label, "delta_prevalence": dprev,
            "adjusted": h.aipw * dprev, "naive": h.naive * dprev, "verdict": h.verdict,
        })
    explained = sum(r["adjusted"] for r in rows)
    return {
        "pre_rate": float(pre[outcome].mean()), "post_rate": float(post[outcome].mean()),
        "rise": rise, "rows": rows, "explained": explained, "unexplained": rise - explained,
    }
