import numpy as np
import pandas as pd
from causalmind import planner as pl


IV = pl.CATALOG["late_delivery"]


def test_breakeven_and_net_value_are_consistent():
    b = pl.breakeven(IV)
    assert abs(pl.net_per_exposed(IV, b)) < 1e-9
    assert pl.net_per_exposed(IV, b + 0.01) > 0 > pl.net_per_exposed(IV, b - 0.01)


def test_evpi_is_nonnegative_and_peaks_near_breakeven():
    b = pl.breakeven(IV)
    far_above = pl.evpi_per_exposed(b + 0.2, 0.02, IV)
    at = pl.evpi_per_exposed(b, 0.02, IV)
    assert far_above < 1e-6 and at > far_above
    assert pl.evpi_per_exposed(b, 0.0001, IV) < at       # less uncertainty -> less to learn


def test_power_calc_scales_inverse_square():
    n1 = pl.power_n_per_arm(0.1, 0.06, lo=1, hi=10**9)
    n2 = pl.power_n_per_arm(0.1, 0.03, lo=1, hi=10**9)
    assert 3.6 < n2 / n1 < 4.4
    assert pl.power_n_per_arm(0.1, 1e-6) == 3000          # capped


def _pilot(effect, n=4000, seed=0, base=0.12):
    rng = np.random.default_rng(seed)
    arm = np.array(["control"] * n + ["remediate"] * n)
    y = np.where(arm == "control", rng.random(2 * n) < base, rng.random(2 * n) < base - effect).astype(int)
    return pd.DataFrame({"arm": arm, "churned": y})


def _cand(prior_mean=0.06, prior_sd=0.03):
    return pl.Candidate("late_delivery", IV, prior_mean, 0.005, prior_mean, prior_sd, pl.breakeven(IV),
                        0.8, 10, 1000, 0, 0, "SUPPORTED")


def test_posterior_shrinks_toward_data_and_tightens():
    cand = _cand()
    post = pl.analyse_pilot(_pilot(0.02), cand)
    assert post.post_sd < cand.prior_sd
    assert 0.02 - 0.02 < post.post_mean < cand.prior_mean
    assert abs(post.pilot_effect - 0.02) < 0.02


def test_decision_follows_evidence():
    assert pl.analyse_pilot(_pilot(0.08, seed=1), _cand()).decision == "GO"
    assert pl.analyse_pilot(_pilot(0.0, seed=2), _cand(0.02, 0.015)).decision == "NO-GO"


def test_risk_aversion_raises_the_bar():
    cand = _cand(0.04, 0.03)
    df = _pilot(0.035, seed=3)
    neutral = pl.analyse_pilot(df, cand, go_threshold=0.5)
    averse = pl.analyse_pilot(df, cand, go_threshold=0.99)
    assert averse.decision == "NO-GO" or neutral.decision == averse.decision
    assert neutral.p_worthwhile == averse.p_worthwhile
