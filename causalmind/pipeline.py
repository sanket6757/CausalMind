"""End-to-end CausalMind loop on the simulated company.

  1. OBSERVE      churn history -> where did it rise?
  2. EXPLAIN      competing causal hypotheses, adjusted effects, refutations, sensitivity
  3. DECIDE       rank interventions by value of information; size and choose pilots
  4. EXPERIMENT   randomized pilots; Bayesian update of each belief; GO / NO-GO
  5. ACT          roll out the GO interventions with a randomized holdout
  6. MEASURE      what actually happened, vs what was predicted
  7. SCORE        compare strategies and estimates against the simulator's ground truth
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import planner as pl
from .engine import decompose_rise, evaluate_hypotheses
from .graph import OBSERVED, assumed_company_graph
from .simulator import TREATMENTS, Company, SimConfig


@dataclass
class PipelineConfig:
    seed: int = 7
    n_boot: int = 60
    pre_months: tuple = (0, 1, 2, 3, 4)
    post_months: tuple = (5, 6, 7, 8, 9, 10, 11)
    pilot_budget: int = 3
    bias_allowance: float = 0.5
    rollout_months: int = 8
    holdout_frac: float = 0.15
    ltv: float = pl.LTV
    go_threshold: float = 0.5   # 0.5 = risk-neutral; higher = more risk-averse
    late_effect: float | None = None  # scenario knob: override true late-delivery effect (log-odds)


def _measure_rollout(df, go, ltv):
    """Compare treated vs randomized holdout, overall (intent-to-treat) and among exposed."""
    out = {}
    tr, ho = df[df.holdout == 0], df[df.holdout == 1]

    def rd(a, b):
        d = float(b.churned.mean() - a.churned.mean())
        se = float(np.sqrt(a.churned.var(ddof=1) / len(a) + b.churned.var(ddof=1) / len(b)))
        return d, se

    d, se = rd(tr, ho)
    out["itt"] = {"reduction": d, "se": se, "lo": d - 1.96 * se, "hi": d + 1.96 * se,
                  "n_treated": len(tr), "n_holdout": len(ho),
                  "churn_treated": float(tr.churned.mean()), "churn_holdout": float(ho.churned.mean())}
    if go:
        exp = df[df[list(go)].sum(axis=1) > 0]
        d2, se2 = rd(exp[exp.holdout == 0], exp[exp.holdout == 1])
        out["exposed"] = {"reduction": d2, "se": se2, "lo": d2 - 1.96 * se2, "hi": d2 + 1.96 * se2,
                          "n_treated": int((exp.holdout == 0).sum()), "n_holdout": int((exp.holdout == 1).sum())}
        costs = sum(pl.CATALOG[t].cost_per_exposed * int(((df[t] == 1) & (df.holdout == 0)).sum()) for t in go)
        avoided = d * len(tr)
        out["economics"] = {"avoided_churners": avoided, "avoided_value": avoided * ltv, "cost": float(costs),
                            "net_value": avoided * ltv - float(costs)}
    return out


def run(cfg: PipelineConfig | None = None, verbose: bool = True) -> dict:
    cfg = cfg or PipelineConfig()
    log = print if verbose else (lambda *a, **k: None)
    sim_cfg = SimConfig(seed=cfg.seed)
    if cfg.late_effect is not None:
        sim_cfg.effects = {**sim_cfg.effects, "late_delivery": cfg.late_effect}
    company = Company(sim_cfg)
    graph = assumed_company_graph()
    res: dict = {"config": asdict(cfg)}

    # 1. OBSERVE ---------------------------------------------------------------------------
    obs, hidden = company.generate_history()
    monthly = obs.groupby("month").churned.mean()
    res["monthly_churn"] = {int(k): float(v) for k, v in monthly.items()}
    res["monthly_prevalence"] = {t: {int(k): float(v) for k, v in obs.groupby("month")[t].mean().items()}
                                 for t in TREATMENTS}
    log(f"[1] observed {len(obs):,} customers over {obs.month.nunique()} months; churn "
        f"{monthly.loc[list(cfg.pre_months)].mean():.1%} -> {monthly.loc[list(cfg.post_months)].mean():.1%}")

    # 2. EXPLAIN ---------------------------------------------------------------------------
    hyps = evaluate_hypotheses(obs, graph, TREATMENTS, observed=OBSERVED, n_boot=cfg.n_boot, seed=cfg.seed)
    decomp = decompose_rise(obs, hyps, cfg.pre_months, cfg.post_months)
    res["hypotheses"] = [h.to_dict() for h in hyps]
    res["decomposition"] = decomp
    for h in hyps:
        log(f"[2] {h.label:22s} raw {h.naive:+.1%}  adjusted {h.aipw:+.1%} "
            f"[{h.ci_lo:+.1%},{h.ci_hi:+.1%}]  -> {h.verdict}")

    # 3. DECIDE ----------------------------------------------------------------------------
    exposed_churn = {t: float(obs.loc[obs[t] == 1, "churned"].mean()) for t in TREATMENTS}
    cands = pl.build_candidates(hyps, company.cfg.n_per_month, exposed_churn,
                                bias_allowance=cfg.bias_allowance, ltv=cfg.ltv, pilot_budget=cfg.pilot_budget)
    res["candidates"] = [{**{k: v for k, v in asdict(c).items() if k != "intervention"},
                          "intervention": asdict(c.intervention)} for c in cands]
    for c in cands:
        log(f"[3] {c.treatment:15s} P(worthwhile)={c.p_worthwhile:.2f} EVPI=${c.evpi_annual:>8,.0f}/yr -> {c.action}")

    # 4. EXPERIMENT ------------------------------------------------------------------------
    rng = np.random.default_rng(cfg.seed + 1000)
    posteriors, pilots = {}, {}
    next_month = obs.month.max() + 1
    for c in cands:
        if c.action != "PILOT":
            continue
        pdf, months = company.run_pilot(c.treatment, c.pilot_n_per_arm, next_month, rng)
        post = pl.analyse_pilot(pdf, c, ltv=cfg.ltv, go_threshold=cfg.go_threshold)
        posteriors[c.treatment] = post
        pilots[c.treatment] = {"n_per_arm": c.pilot_n_per_arm, "months": int(months),
                               "churn_control": float(pdf[pdf.arm == "control"].churned.mean()),
                               "churn_remediate": float(pdf[pdf.arm == "remediate"].churned.mean())}
        log(f"[4] pilot {c.treatment:15s} observational {c.est:+.1%} -> experiment {post.pilot_effect:+.1%} "
            f"(+/-{1.96 * post.pilot_se:.1%}); posterior {post.post_mean:+.1%}; "
            f"P(worthwhile)={post.p_worthwhile:.2f} -> {post.decision}")
    res["posteriors"] = {k: asdict(v) for k, v in posteriors.items()}
    res["pilots"] = pilots

    # 5. ACT -------------------------------------------------------------------------------
    go = [t for t, p in posteriors.items() if p.decision == "GO"]
    # candidates that were not piloted but are clearly worthwhile can proceed on prior alone
    go += [c.treatment for c in cands if c.action == "ACT WITHOUT PILOT"]
    plan = {t: pl.CATALOG[t].efficacy for t in go}
    res["go"] = go
    first = int(obs.month.max()) + 1 + max([p["months"] for p in pilots.values()] or [0])
    months = range(first, first + cfg.rollout_months)
    roll = company.run_rollout(plan, months, cfg.holdout_frac, np.random.default_rng(cfg.seed + 2000))
    log(f"[5] rolling out {go or 'nothing'} for {cfg.rollout_months} months with {cfg.holdout_frac:.0%} holdout")

    # 6. MEASURE ---------------------------------------------------------------------------
    meas = _measure_rollout(roll, go, cfg.ltv)
    exp_red = sum(
        roll[t].mean() * pl.CATALOG[t].efficacy * posteriors[t].post_mean for t in go if t in posteriors
    ) if go else 0.0
    meas["predicted_itt_reduction"] = float(exp_red)
    res["rollout"] = {"months": [int(first), int(first + cfg.rollout_months - 1)], "plan": plan, **meas}
    if go:
        i = meas["itt"]
        log(f"[6] churn {i['churn_holdout']:.2%} (holdout) vs {i['churn_treated']:.2%} (treated): reduction "
            f"{i['reduction']:.2%} [{i['lo']:.2%},{i['hi']:.2%}] vs predicted {exp_red:.2%}; "
            f"net value ${meas['economics']['net_value']:,.0f}")

    # 7. SCORE (oracle: uses ground truth the engine never sees) ----------------------------
    truth = {}
    post_mask = obs.month.isin(cfg.post_months).to_numpy()
    pre_mask = obs.month.isin(cfg.pre_months).to_numpy()
    for h in hyps:
        t = h.treatment
        true_att = company.true_att(obs, hidden, t)
        truth[t] = {
            "true_att": true_att,
            "true_rise_contribution": company.true_excess_churn(obs, hidden, t, post_mask)
            - company.true_excess_churn(obs, hidden, t, pre_mask),
            "naive_error": h.naive - true_att,
            "adjusted_error": h.aipw - true_att,
            "posterior_error": (posteriors[t].post_mean - true_att) if t in posteriors else None,
            "pilot_error": (posteriors[t].pilot_effect - true_att) if t in posteriors else None,
            "ci_covers_truth": bool(h.ci_lo <= true_att <= h.ci_hi),
            "truly_worthwhile": bool(true_att > pl.breakeven(pl.CATALOG[t], cfg.ltv)),
        }
    res["truth"] = truth

    costs = {t: pl.CATALOG[t].cost_per_exposed for t in TREATMENTS}
    eff = {t: pl.CATALOG[t].efficacy for t in TREATMENTS}
    score_seed = cfg.seed + 3000
    naive_pick = [h.treatment for h in hyps if h.naive >= 0.01]
    adj_pick = [c.treatment for c in cands if c.net_per_exposed > 0]
    oracle_pick = [t for t, v in truth.items() if v["truly_worthwhile"]]
    strategies = {
        "Do nothing": {},
        "Fix everything": {t: eff[t] for t in TREATMENTS},
        "Correlation playbook (act on raw gaps >= 1 pt)": {t: eff[t] for t in naive_pick},
        "Adjusted estimates only (no experiments)": {t: eff[t] for t in adj_pick},
        "CausalMind (pilot, update, roll out)": plan,
        "Oracle (knows true effects)": {t: eff[t] for t in oracle_pick},
    }
    res["strategies"] = {}
    for name, p in strategies.items():
        r = company.evaluate_plan(p, months, score_seed, cfg.ltv, costs)
        r["treatments"] = sorted(p)
        res["strategies"][name] = r
        log(f"[7] {name:48s} net ${r['net']:>10,.0f}  (avoided {r['avoided']:.0f} churners, cost ${r['cost']:,.0f})")
    return res


def save(res: dict, path: str):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))

    with open(path, "w") as f:
        json.dump(res, f, indent=2, default=conv)
