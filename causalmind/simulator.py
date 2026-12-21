"""A synthetic subscription company with a known causal structure.

Why a simulator? Real organizations never reveal the true causal effect of a decision,
so a causal engine can't be *scored* on real data. Here we know the structural equations,
so every estimate CausalMind produces can be checked against ground truth.

Structure (what really happens in this company)
-----------------------------------------------
* Customers differ by segment, region, tenure, usage and order volume.
* Four exposures may hit a customer: a price increase, a late delivery, a product
  defect, and a slow first support response.
* Churn depends on the first three exposures. **Slow support has NO causal effect**:
  it only *correlates* with churn because defects create tickets, tickets create slow
  responses, and defects cause churn. (A classic spurious driver.)
* The price increase was targeted at high-usage accounts, who are loyal anyway, so the
  naive comparison *understates* its harm (negative confounding).
* An unobserved variable (account-manager attention) lowers both late deliveries and
  churn, so even a well-adjusted observational estimate of late delivery is biased
  upward. Only an experiment can settle that one.
* Regimes change over time (price rollout, delivery degradation, a defect spike), which
  produces the churn increase the platform is asked to explain.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TREATMENTS = ["price_increase", "late_delivery", "product_defect", "slow_support"]
SEGMENTS = ["smb", "mid", "enterprise"]
REGIONS = ["north", "south", "west"]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class SimConfig:
    n_per_month: int = 4000
    n_months: int = 12
    seed: int = 7
    intercept: float = -3.1
    # True causal effects on churn log-odds (slow_support is deliberately zero).
    effects: dict = field(
        default_factory=lambda: {
            "price_increase": 0.55,
            "late_delivery": 0.45,
            "product_defect": 0.90,
            "slow_support": 0.0,
        }
    )
    # Unobserved "account attention" U: lowers late deliveries and lowers churn.
    u_on_late: float = -0.8
    u_on_churn: float = -0.55
    # Regime changes (month index at which each starts)
    price_start_month: int = 5
    late_shift_month: int = 6
    defect_shift_month: int = 8
    season_months: tuple = (5, 6)  # direct seasonal bump in churn


class Company:
    """Structural causal model of the company. Generates data, interventions, truth."""

    def __init__(self, config: SimConfig | None = None):
        self.cfg = config or SimConfig()

    # ------------------------------------------------------------------ data
    def draw_population(self, months, n_per_month: int, rng: np.random.Generator):
        """Draw customers and their exposures (no churn outcome yet)."""
        c = self.cfg
        month = np.repeat(np.asarray(list(months)), n_per_month)
        n = len(month)
        seg = rng.choice(3, size=n, p=[0.5, 0.3, 0.2])
        reg = rng.choice(3, size=n, p=[0.4, 0.35, 0.25])
        tenure = np.clip(rng.gamma(2.0, 10.0, size=n), 1, 72)
        usage = rng.normal(np.array([0.0, 0.3, 0.8])[seg], 1.0)
        order_volume = np.exp(rng.normal(np.array([2.0, 3.0, 4.2])[seg], 0.6))
        hidden_u = rng.normal(np.array([0.0, 0.2, 0.4])[seg], 1.0)

        smb, mid, ent = seg == 0, seg == 1, seg == 2
        south = reg == 1
        tenure_z = (tenure - 20) / 15
        vol_z = (np.log(order_volume) - 3.0) / 0.9

        # Price increase: targeted at high-usage / larger accounts after rollout starts.
        logit_price = np.where(
            month >= c.price_start_month, -1.4 + 0.9 * usage + 0.6 * ent + 0.3 * mid, -4.0
        )
        price = rng.random(n) < sigmoid(logit_price)
        # Late delivery: region + order volume + degradation over time + hidden attention.
        logit_late = (
            -1.5 + 0.7 * south + 0.35 * vol_z + 0.8 * (month >= c.late_shift_month)
            + c.u_on_late * hidden_u
        )
        late = rng.random(n) < sigmoid(logit_late)
        # Product defect: SMB / newer customers, with a defect spike late in the year.
        logit_def = -2.6 + 0.5 * smb - 0.25 * tenure_z + 1.1 * (month >= c.defect_shift_month)
        defect = rng.random(n) < sigmoid(logit_def)
        # Tickets are driven by defects and late deliveries; slow support follows tickets.
        tickets = rng.poisson(np.exp(-1.2 + 1.0 * defect + 0.35 * late + 0.2 * vol_z))
        logit_slow = -1.8 + 0.85 * tickets - 0.5 * ent
        slow = rng.random(n) < sigmoid(logit_slow)

        obs = pd.DataFrame(
            {
                "month": month,
                "segment": pd.Categorical(np.array(SEGMENTS)[seg], categories=SEGMENTS),
                "region": pd.Categorical(np.array(REGIONS)[reg], categories=REGIONS),
                "tenure_months": tenure,
                "usage_score": usage,
                "order_volume": order_volume,
                "price_increase": price.astype(int),
                "late_delivery": late.astype(int),
                "product_defect": defect.astype(int),
                "ticket_count": tickets.astype(int),
                "slow_support": slow.astype(int),
            }
        )
        hidden = pd.DataFrame({"account_attention": hidden_u})
        return obs, hidden

    def churn_logit(self, obs: pd.DataFrame, hidden: pd.DataFrame, overrides: dict | None = None):
        """Structural equation for churn. `overrides` implements do(T=value)."""
        c = self.cfg
        o = overrides or {}
        n = len(obs)

        def get(k):
            return o[k] if k in o else obs[k].to_numpy()

        seg = obs["segment"].astype(str).to_numpy()
        reg = obs["region"].astype(str).to_numpy()
        month = obs["month"].to_numpy()
        eta = np.full(n, c.intercept, dtype=float)
        for t in TREATMENTS:
            eta = eta + c.effects[t] * get(t)
        eta = eta - 0.50 * obs["usage_score"].to_numpy()
        eta = eta - 0.35 * (obs["tenure_months"].to_numpy() - 20) / 15
        eta = eta + 0.4 * (seg == "smb") - 0.5 * (seg == "enterprise") + 0.15 * (reg == "south")
        eta = eta + 0.25 * np.isin(month, c.season_months)
        eta = eta + c.u_on_churn * hidden["account_attention"].to_numpy()
        return eta

    def churn_prob(self, obs, hidden, overrides=None):
        return sigmoid(self.churn_logit(obs, hidden, overrides))

    def generate_history(self):
        """Months 0..n_months-1 of observed data (plus the hidden column, for scoring only)."""
        rng = np.random.default_rng(self.cfg.seed)
        obs, hid = self.draw_population(range(self.cfg.n_months), self.cfg.n_per_month, rng)
        p = self.churn_prob(obs, hid)
        obs["churned"] = (rng.random(len(obs)) < p).astype(int)
        obs.insert(0, "customer_id", np.arange(len(obs)))
        return obs, hid

    # ----------------------------------------------------------------- truth
    def true_att(self, obs, hidden, treatment, mask=None) -> float:
        """True effect of exposure on churn probability among exposed customers."""
        exposed = obs[treatment].to_numpy() == 1
        if mask is not None:
            exposed = exposed & mask
        p1 = self.churn_prob(obs, hidden, {treatment: 1})
        p0 = self.churn_prob(obs, hidden, {treatment: 0})
        return float((p1 - p0)[exposed].mean())

    def true_excess_churn(self, obs, hidden, treatment, mask=None) -> float:
        """Churn rate (over all customers in mask) that is attributable to the exposure."""
        t = obs[treatment].to_numpy()
        p1 = self.churn_prob(obs, hidden, {treatment: 1})
        p0 = self.churn_prob(obs, hidden, {treatment: 0})
        vals = t * (p1 - p0)
        if mask is not None:
            vals = vals[mask]
        return float(vals.mean())

    # ----------------------------------------------------------- interventions
    def run_pilot(self, treatment: str, n_per_arm: int, first_month: int, rng: np.random.Generator):
        """Randomized pilot among customers who are currently exposed.

        Arm 'remediate' removes the exposure (do(T=0)); arm 'control' is the status quo.
        Recruitment runs month by month until enough exposed customers are available.
        Returns (frame, months_needed).
        """
        need = 2 * n_per_arm
        parts, got, month = [], 0, first_month
        while got < need:
            obs, hid = self.draw_population([month], self.cfg.n_per_month, rng)
            keep = obs[treatment].to_numpy() == 1
            parts.append((obs[keep].reset_index(drop=True), hid[keep].reset_index(drop=True)))
            got += int(keep.sum())
            month += 1
        obs = pd.concat([p[0] for p in parts], ignore_index=True).iloc[:need].copy()
        hid = pd.concat([p[1] for p in parts], ignore_index=True).iloc[:need].copy()
        arm = np.array(["remediate"] * n_per_arm + ["control"] * n_per_arm)
        arm = rng.permutation(arm)
        remediated = arm == "remediate"
        p = self.churn_prob(obs, hid, {treatment: np.where(remediated, 0, 1)})
        obs["arm"] = arm
        obs["churned"] = (rng.random(len(obs)) < p).astype(int)
        return obs, month - first_month

    def run_rollout(self, plan: dict, months, holdout_frac: float, rng: np.random.Generator):
        """Roll out interventions to customers with a randomized holdout group.

        `plan` maps treatment -> efficacy (share of exposed customers actually remediated).
        """
        obs, hid = self.draw_population(months, self.cfg.n_per_month, rng)
        n = len(obs)
        holdout = rng.random(n) < holdout_frac
        overrides = {}
        for t, eff in plan.items():
            exposed = obs[t].to_numpy() == 1
            fixed = exposed & ~holdout & (rng.random(n) < eff)
            overrides[t] = np.where(fixed, 0, obs[t].to_numpy())
        p = self.churn_prob(obs, hid, overrides)
        obs["holdout"] = holdout.astype(int)
        obs["churned"] = (rng.random(n) < p).astype(int)
        return obs

    def evaluate_plan(self, plan: dict, months, seed: int, ltv: float = 1200.0, costs: dict | None = None):
        """Low-noise *true* impact of a plan (uses probabilities, common random numbers).

        Returns dict with avoided churners, intervention cost and net value in the given months.
        Used only for scoring strategies against ground truth, never by the engine.
        """
        rng = np.random.default_rng(seed)
        obs, hid = self.draw_population(months, self.cfg.n_per_month, rng)
        n = len(obs)
        base = self.churn_prob(obs, hid).sum()
        overrides, cost = {}, 0.0
        for t, eff in plan.items():
            exposed = obs[t].to_numpy() == 1
            fixed = exposed & (rng.random(n) < eff)
            overrides[t] = np.where(fixed, 0, obs[t].to_numpy())
            cost += (costs or {}).get(t, 0.0) * exposed.sum()
        after = self.churn_prob(obs, hid, overrides).sum()
        avoided = float(base - after)
        return {"customers": n, "baseline_churners": float(base), "avoided": avoided,
                "cost": float(cost), "net": avoided * ltv - float(cost)}
