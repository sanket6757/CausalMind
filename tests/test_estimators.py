import numpy as np
import pandas as pd
from causalmind import estimators as E
from causalmind.graph import assumed_company_graph, OBSERVED
from causalmind.simulator import Company, SimConfig


def toy(n=20000, effect=0.10, seed=0):
    """Confounded toy: z raises both exposure and outcome; true ATT = `effect` (additive prob)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = (rng.random(n) < 1 / (1 + np.exp(-(z)))).astype(int)
    p = np.clip(0.2 + 0.08 * z + effect * t, 0.01, 0.99)
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({"z": z, "t": t, "y": y})


def test_adjustment_removes_confounding_bias():
    df = toy()
    e = E.estimate_att(df, "t", "y", ["z"])
    assert abs(e.naive - 0.10) > 0.03          # raw gap is biased
    assert abs(e.aipw - 0.10) < 0.025          # adjusted estimate is close


def test_bootstrap_interval_contains_truth_and_p_small():
    df = toy(8000)
    e = E.estimate_att(df, "t", "y", ["z"])
    s = E.summarize(e.aipw, E.bootstrap_att(df, "t", "y", ["z"], n_boot=40))
    assert s["lo"] < 0.10 < s["hi"] and s["p"] < 0.01


def test_placebo_refutation_passes_on_real_effect():
    df = toy(8000)
    mean, sd, ok = E.placebo_refutation(df, "t", "y", ["z"], n_rep=10)
    assert ok and abs(mean) < 0.02


def test_null_effect_ci_covers_zero():
    df = toy(8000, effect=0.0, seed=5)
    e = E.estimate_att(df, "t", "y", ["z"])
    s = E.summarize(e.aipw, E.bootstrap_att(df, "t", "y", ["z"], n_boot=40))
    assert s["lo"] < 0 < s["hi"]


def test_e_value_known_values():
    assert abs(E.e_value(2.0) - (2 + np.sqrt(2))) < 1e-9
    assert E.e_value(1.0) == 1.0
    assert abs(E.e_value(0.5) - E.e_value(2.0)) < 1e-9     # symmetric in direction


def test_company_data_price_effect_recovered_after_adjustment():
    """Averaged over seeds (one seed can be a ~3-sigma draw): adjustment removes the targeting bias."""
    g = assumed_company_graph()
    adj = g.adjustment_set("price_increase", "churned", OBSERVED)
    adj_err, naive_err = [], []
    for seed in range(300, 304):
        c = Company(SimConfig(n_per_month=3000, n_months=12, seed=seed))
        obs, hid = c.generate_history()
        e = E.estimate_att(obs, "price_increase", "churned", adj)
        truth = c.true_att(obs, hid, "price_increase")
        adj_err.append(e.aipw - truth)
        naive_err.append(e.naive - truth)
    assert abs(np.mean(adj_err)) < 0.006
    assert abs(np.mean(naive_err)) > 0.015      # the raw gap understates the harm
