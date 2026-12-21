import numpy as np
from causalmind.simulator import Company, SimConfig, TREATMENTS


def small(seed=1):
    return Company(SimConfig(n_per_month=1500, n_months=6, seed=seed,
                             price_start_month=2, late_shift_month=3, defect_shift_month=4))


def test_reproducible_and_shape():
    a, _ = small().generate_history()
    b, _ = small().generate_history()
    assert a.equals(b)
    assert len(a) == 1500 * 6 and a.churned.isin([0, 1]).all()


def test_slow_support_has_zero_true_effect_but_positive_raw_gap():
    c = Company(SimConfig(n_per_month=3000, n_months=12, seed=3))
    obs, hid = c.generate_history()
    assert c.true_att(obs, hid, "slow_support") == 0.0
    raw = obs[obs.slow_support == 1].churned.mean() - obs[obs.slow_support == 0].churned.mean()
    assert raw > 0.005


def test_true_effects_ordered_like_config():
    c = small()
    obs, hid = c.generate_history()
    att = {t: c.true_att(obs, hid, t) for t in TREATMENTS}
    assert att["product_defect"] > att["price_increase"] > att["slow_support"] == 0.0


def test_pilot_is_randomized_and_effect_has_right_sign():
    c = small()
    rng = np.random.default_rng(0)
    df, months = c.run_pilot("product_defect", 1500, 6, rng)
    assert (df.product_defect == 1).all() and (df.arm == "control").sum() == 1500
    ctrl, rem = df[df.arm == "control"].churned.mean(), df[df.arm == "remediate"].churned.mean()
    assert ctrl > rem and months >= 1


def test_plan_evaluation_do_nothing_is_zero_and_fixing_defects_helps():
    c = small()
    assert c.evaluate_plan({}, range(6, 8), 1)["net"] == 0
    assert c.evaluate_plan({"product_defect": 0.7}, range(6, 8), 1)["avoided"] > 0
