"""Intervention planner: which fixes are worth doing, and which are worth *testing first*?

For each candidate intervention we know:
  efficacy        share of exposed customers the fix actually protects
  cost_per_exposed cost of applying it to one exposed customer
  LTV             value of keeping one customer
so the net value per exposed customer is  efficacy * LTV * tau - cost,  where tau is the
(unknown) causal effect of the exposure on churn. It is positive only if tau > breakeven.

Observational estimates are treated as a *prior*, with extra spread for unmeasured
confounding (bias allowance). The expected value of perfect information (EVPI) says how
much that uncertainty could cost us, and so how much a pilot is worth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Intervention:
    treatment: str
    name: str
    description: str
    cost_per_exposed: float
    efficacy: float


LTV = 1200.0

CATALOG = {
    "price_increase": Intervention(
        "price_increase", "Roll back price rise for exposed accounts",
        "Revert or grandfather the new price for accounts hit by the increase.", 40.0, 0.80),
    "late_delivery": Intervention(
        "late_delivery", "Priority logistics for at-risk orders",
        "Expedite fulfilment for the regions / order sizes that are slipping.", 22.0, 0.60),
    "product_defect": Intervention(
        "product_defect", "Proactive defect remediation + credit",
        "Contact affected customers, replace the product, and apply a goodwill credit.", 38.0, 0.70),
    "slow_support": Intervention(
        "slow_support", "Support SLA upgrade",
        "Add capacity so first response lands within the SLA.", 9.0, 0.90),
}


def breakeven(iv: Intervention, ltv: float = LTV) -> float:
    return iv.cost_per_exposed / (iv.efficacy * ltv)


def net_per_exposed(iv: Intervention, tau: float, ltv: float = LTV) -> float:
    return iv.efficacy * ltv * tau - iv.cost_per_exposed


def bias_sd(point: float, bias_allowance: float, floor: float = 0.01) -> float:
    """Extra prior spread for unmeasured confounding: a fraction of the estimate, with a floor."""
    return max(bias_allowance * abs(point), floor)


def prior_for(point: float, se: float, bias_allowance: float = 0.5):
    return point, float(np.hypot(se, bias_sd(point, bias_allowance)))


def prob_worthwhile(mean: float, sd: float, b: float) -> float:
    return float(1 - stats.norm.cdf((b - mean) / sd))


def evpi_per_exposed(mean: float, sd: float, iv: Intervention, ltv: float = LTV) -> float:
    """E[max(net,0)] - max(E[net],0) for net = k*tau - c, tau ~ N(mean, sd^2)."""
    k = iv.efficacy * ltv
    b = breakeven(iv, ltv)
    d = (mean - b) / sd
    e_max_tau_minus_b = sd * stats.norm.pdf(d) + (mean - b) * stats.norm.cdf(d)
    return float(k * (e_max_tau_minus_b - max(mean - b, 0.0)))


@dataclass
class Candidate:
    treatment: str
    intervention: Intervention
    est: float
    se: float
    prior_mean: float
    prior_sd: float
    breakeven: float
    p_worthwhile: float
    net_per_exposed: float
    exposed_per_year: float
    annual_value_now: float       # expected net value of acting now on the prior mean
    evpi_annual: float            # value of resolving the uncertainty
    verdict: str
    action: str = ""
    pilot_n_per_arm: int = 0
    pilot_months: float = 0.0


def power_n_per_arm(p_bar: float, effect: float, alpha=0.05, power=0.8, lo=400, hi=3000) -> int:
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    n = 2 * z**2 * p_bar * (1 - p_bar) / max(effect, 1e-4) ** 2
    return int(np.clip(np.ceil(n), lo, hi))


def build_candidates(hyps, n_per_month: int, exposed_churn: dict, bias_allowance=0.5, ltv=LTV,
                     pilot_budget=3, min_evpi=5000.0, max_pilot_months=5.0):
    """Rank interventions and choose which to pilot. `hyps` come from the engine."""
    cands = []
    for h in hyps:
        iv = CATALOG[h.treatment]
        m, s = prior_for(h.aipw, h.se, bias_allowance)
        b = breakeven(iv, ltv)
        exposed_year = h.prevalence * n_per_month * 12
        net = net_per_exposed(iv, m, ltv)
        c = Candidate(
            treatment=h.treatment, intervention=iv, est=h.aipw, se=h.se, prior_mean=m, prior_sd=s,
            breakeven=b, p_worthwhile=prob_worthwhile(m, s, b), net_per_exposed=net,
            exposed_per_year=exposed_year, annual_value_now=max(net, 0) * exposed_year,
            evpi_annual=evpi_per_exposed(m, s, iv, ltv) * exposed_year, verdict=h.verdict,
        )
        # Pilot sizing: detect the break-even effect with 80% power.
        c.pilot_n_per_arm = power_n_per_arm(exposed_churn[h.treatment], b)
        c.pilot_months = 2 * c.pilot_n_per_arm / max(h.prevalence * n_per_month, 1)
        cands.append(c)
    ranked = sorted(cands, key=lambda c: c.evpi_annual, reverse=True)
    used = 0
    for c in ranked:
        worth_testing = c.evpi_annual >= min_evpi
        if worth_testing and c.pilot_months > max_pilot_months:
            c.action = "DEFER"            # a pilot this slow would not pay for itself
        elif worth_testing and used < pilot_budget:
            c.action, used = "PILOT", used + 1
        elif c.p_worthwhile < 0.15:
            c.action = "DEPRIORITISE"
        else:
            c.action = "ACT WITHOUT PILOT" if c.p_worthwhile > 0.9 else "MONITOR"
    return ranked


@dataclass
class Posterior:
    treatment: str
    prior_mean: float
    prior_sd: float
    pilot_effect: float
    pilot_se: float
    post_mean: float
    post_sd: float
    breakeven: float
    p_worthwhile: float
    decision: str
    net_per_exposed: float
    close_call: bool = False


def analyse_pilot(pilot_df, cand: Candidate, ltv=LTV, go_threshold=0.5) -> Posterior:
    """Randomized pilot -> effect = control churn - remediated churn among exposed customers.
    Normal-normal update of the observational prior.

    Net value is linear in the effect, so a risk-neutral decision maker should GO exactly when the
    posterior mean exceeds break-even, i.e. P(worthwhile) >= 0.5. Raise `go_threshold` (e.g. 0.8)
    to encode risk aversion; that costs expected value but avoids funding marginal fixes."""
    a = pilot_df[pilot_df.arm == "control"].churned
    r = pilot_df[pilot_df.arm == "remediate"].churned
    eff = float(a.mean() - r.mean())
    se = float(np.sqrt(a.var(ddof=1) / len(a) + r.var(ddof=1) / len(r)))
    w0, w1 = 1 / cand.prior_sd**2, 1 / se**2
    pm = (w0 * cand.prior_mean + w1 * eff) / (w0 + w1)
    psd = float(np.sqrt(1 / (w0 + w1)))
    p = prob_worthwhile(pm, psd, cand.breakeven)
    decision = "GO" if p >= go_threshold else "NO-GO"
    return Posterior(cand.treatment, cand.prior_mean, cand.prior_sd, eff, se, float(pm), psd,
                     cand.breakeven, p, decision, net_per_exposed(cand.intervention, pm, ltv),
                     close_call=bool(0.3 < p < 0.7))
