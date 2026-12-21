import numpy as np
import pandas as pd
import pytest

from conftest import register
from test_data_engine import upload
from app.services import causal_engine as ce, causal_methods as cm


@pytest.fixture
def proj(client, user):
    p = client.post(f"/api/v1/orgs/{user['org']}/projects", json={"name": "p"}, headers=user["h"]).json()
    return {**user, "project": p["id"]}


def base(p):
    return f"/api/v1/orgs/{p['org']}"


def sim_continuous(n=4000, effect=2.0, seed=0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    seg = rng.choice(["a", "b", "c"], n)
    t = (rng.random(n) < 1 / (1 + np.exp(-(0.9 * x1 + 0.5 * x2)))).astype(int)
    y = effect * t + 1.5 * x1 + 0.8 * x2 + rng.normal(size=n)
    return pd.DataFrame({"t": t, "y": y, "x1": x1, "x2": x2, "seg": seg})


def sim_binary(n=12000, seed=0):
    """Binary outcome; truth computed by simulation from the structural equation."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = (rng.random(n) < 1 / (1 + np.exp(-(1.0 * x)))).astype(int)
    eta = -1.0 + 0.8 * t + 0.9 * x
    sig = lambda z: 1 / (1 + np.exp(-z))
    y = (rng.random(n) < sig(eta)).astype(int)
    ate = float(np.mean(sig(-1.0 + 0.8 + 0.9 * x) - sig(-1.0 + 0.9 * x)))
    att = float(np.mean((sig(-1.0 + 0.8 + 0.9 * x) - sig(-1.0 + 0.9 * x))[t == 1]))
    return pd.DataFrame({"t": t, "y": y, "x": x}), ate, att


# ------------------------------------------------------------ estimators recover truth
def test_all_adjusted_methods_recover_continuous_effect_and_naive_is_biased():
    D = cm.prepare(sim_continuous(), "t", "y", ["x1", "x2"])
    naive = cm.est_naive(D)["ate"]
    assert naive > 3.0                                           # confounded: truth is 2.0
    for m in ["regression_adjustment", "ipw", "aipw", "matching"]:
        assert abs(cm.METHODS[m](D)["ate"] - 2.0) < 0.2, m
    assert abs(cm.est_stratification(D)["ate"] - 2.0) < 0.35     # 5 strata remove most, not all, of the bias


def test_binary_outcome_matches_structural_truth():
    df, ate, att = sim_binary()
    D = cm.prepare(df, "t", "y", ["x"])
    assert cm.est_naive(D)["ate"] - ate > 0.05                   # raw gap overstates
    r = cm.est_aipw(D)
    assert abs(r["ate"] - ate) < 0.025 and abs(r["att"] - att) < 0.025
    assert abs(cm.est_regression(D)["att"] - att) < 0.025


def test_bootstrap_ci_coverage_across_seeds():
    """A single 95% interval misses 1 time in 20, so test the coverage RATE over several datasets."""
    hits = 0
    for seed in range(10):
        D = cm.prepare(sim_continuous(1500, seed=100 + seed), "t", "y", ["x1", "x2"])
        reps = cm.bootstrap(D, ["aipw"], n_boot=40, seed=seed)["aipw"]["ate"]
        iv = cm.interval(cm.est_aipw(D)["ate"], reps)
        hits += iv["lo"] < 2.0 < iv["hi"]
        assert iv["p"] < 1e-3                                            # and the effect is always detected
    assert hits >= 8                                                      # P(>=8/10 | nominal 95%) > 0.99


def test_unconfounded_null_effect_is_not_significant():
    df = sim_continuous(effect=0.0, seed=5)
    D = cm.prepare(df, "t", "y", ["x1", "x2"])
    iv = cm.interval(cm.est_aipw(D)["ate"], cm.bootstrap(D, ["aipw"], n_boot=60)["aipw"]["ate"])
    assert iv["lo"] < 0 < iv["hi"]


def test_refutation_placebo_near_zero_and_detects_nothing_wrong():
    D = cm.prepare(sim_continuous(3000), "t", "y", ["x1", "x2"])
    ref = cm.refute(D, cm.est_aipw(D)["ate"])
    assert abs(ref["placebo_treatment"]["mean_effect"]) < 0.1
    assert all(v["passed"] for v in ref.values())


def test_omitted_confounder_is_detected_by_comparison_with_oracle():
    df = sim_continuous()
    bad = cm.est_aipw(cm.prepare(df, "t", "y", ["x2"]))["ate"]      # forgot x1
    good = cm.est_aipw(cm.prepare(df, "t", "y", ["x1", "x2"]))["ate"]
    assert abs(bad - 2.0) > 0.4 > abs(good - 2.0)                    # unmeasured confounding really does bias


def test_e_value_reference_values():
    assert cm.e_value(2.0) == pytest.approx(2 + np.sqrt(2))
    assert cm.e_value(0.5) == pytest.approx(cm.e_value(2.0))
    assert cm.e_value(1.0) == 1.0


def test_overlap_violation_is_flagged():
    rng = np.random.default_rng(0)
    x = rng.normal(size=3000)
    t = (x + rng.normal(0, 0.05, 3000) > 0).astype(int)              # treatment almost deterministic in x
    df = pd.DataFrame({"t": t, "y": 2 * t + x + rng.normal(size=3000), "x": x})
    D = cm.prepare(df, "t", "y", ["x"])
    ov = cm.overlap(D)
    assert not ov["ok"] and ov["share_outside_05_95"] > 0.3


# ------------------------------------------------------------ heterogeneity
def test_cate_recovers_heterogeneous_effects():
    rng = np.random.default_rng(2)
    n = 6000
    x = rng.normal(size=n)
    seg = rng.choice(["A", "B"], n)
    t = rng.integers(0, 2, n)                                       # randomised
    tau = np.where(seg == "A", 3.0, 1.0)
    y = tau * t + x + rng.normal(size=n)
    D = cm.prepare(pd.DataFrame({"t": t, "y": y, "x": x, "seg": seg}), "t", "y", ["x", "seg"])
    res = cm.cate_segments(D, cm.dr_scores(D, flexible=False), ["seg"])
    seg_res = res["by_covariate"][0]
    got = {r["segment"]: r["cate"] for r in seg_res["segments"]}
    assert abs(got["A"] - 3.0) < 0.3 and abs(got["B"] - 1.0) < 0.3 and seg_res["heterogeneous"]


def test_homogeneous_effect_not_called_heterogeneous():
    df = sim_continuous(5000, seed=9)
    D = cm.prepare(df, "t", "y", ["x1", "x2", "seg"])
    res = cm.cate_segments(D, cm.dr_scores(D, flexible=False), ["seg"])
    assert not res["by_covariate"][0]["heterogeneous"]


# ------------------------------------------------------------ DiD
def sim_did(n_units=400, periods=8, effect=1.5, diverge=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    start = periods // 2
    for u in range(n_units):
        g = int(u < n_units // 2)
        ua = rng.normal()
        for p in range(periods):
            post = int(p >= start)
            y = 5 + 2 * g + 0.5 * p + diverge * g * p + effect * g * post + ua + rng.normal(0, .5)
            rows.append({"unit": u, "period": p, "group": g, "post": post, "y": y})
    return pd.DataFrame(rows)


def test_did_recovers_effect_and_parallel_trends_pass():
    r = cm.did(sim_did(), "y", "group", "post", "period", unit="unit")
    assert abs(r["att"] - 1.5) < 0.2 and r["lo"] < 1.5 < r["hi"]
    assert r["parallel_trends"]["tested"] and r["parallel_trends"]["passed"]


def test_did_flags_violated_parallel_trends():
    r = cm.did(sim_did(diverge=0.4, seed=1), "y", "group", "post", "period", unit="unit")
    assert r["parallel_trends"]["tested"] and not r["parallel_trends"]["passed"]
    assert abs(r["att"] - 1.5) > 0.5                                  # and the estimate really is biased


def test_did_with_treat_start_derives_post():
    d = sim_did()
    r = cm.did(d.drop(columns="post"), "y", "group", None, "period", treat_start=4, unit="unit")
    assert abs(r["att"] - 1.5) < 0.2


# ------------------------------------------------------------ IV
def sim_iv(n=6000, strength=1.2, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=n)                                           # unobserved confounder
    z = rng.normal(size=n)
    t = strength * z + u + rng.normal(size=n)
    y = 2.0 * t + 3.0 * u + rng.normal(size=n)
    return pd.DataFrame({"y": y, "t": t, "z": z})


def test_iv_recovers_effect_where_ols_is_biased():
    r = cm.iv_2sls(sim_iv(), "y", "t", ["z"])
    assert abs(r["late"] - 2.0) < 0.2 and r["lo"] < 2.0 < r["hi"]
    # OLS asymptote = 2 + 3*cov(u,t)/var(t) = 2 + 3/3.44 = 2.87: biased by the unobserved confounder
    assert abs(r["ols_estimate"] - 2.87) < 0.15
    assert r["first_stage_F"] > 100 and not r["weak_instrument"]
    assert r["assumptions"]["exclusion"]["testable"] is False


def test_weak_instrument_is_flagged():
    r = cm.iv_2sls(sim_iv(n=600, strength=0.05, seed=2), "y", "t", ["z"])
    assert r["weak_instrument"] and r["first_stage_F"] < 10


def test_iv_overidentification_test_catches_invalid_instrument():
    rng = np.random.default_rng(3)
    n = 8000
    u = rng.normal(size=n); z1, z2 = rng.normal(size=n), rng.normal(size=n)
    t = z1 + z2 + u + rng.normal(size=n)
    y = 2 * t + 3 * u + 1.5 * z2 + rng.normal(size=n)                 # z2 violates exclusion
    r = cm.iv_2sls(pd.DataFrame({"y": y, "t": t, "z1": z1, "z2": z2}), "y", "t", ["z1", "z2"])
    assert not r["overid_test"]["passed"]


# ------------------------------------------------------------ graph / identification
def test_graph_typo_is_not_silently_treated_as_latent():
    with pytest.raises(Exception, match="unknown column"):
        ce.build_graph("t", "y", [], edges=[["x_typo", "t"], ["t", "y"]], columns=["t", "y", "x"], latent=["u"])


def test_graph_rejects_cycles_and_unknown_nodes():
    with pytest.raises(Exception, match="cycle"):
        ce.build_graph("t", "y", [], edges=[["t", "y"], ["y", "m"], ["m", "t"]])
    with pytest.raises(Exception, match="unknown column"):
        ce.build_graph("t", "y", [], edges=[["zzz", "t"], ["t", "y"]], columns=["t", "y"])


def test_graph_excludes_post_treatment_variables_from_adjustment():
    g = ce.build_graph("t", "y", ["x", "m"], edges=[["x", "t"], ["x", "y"], ["t", "m"], ["m", "y"], ["t", "y"]],
                       columns=["t", "y", "x", "m"])
    assert g["adjustment_set"] == ["x"] and g["identified"] and "m" in g["descendants_of_treatment"]


def test_graph_reports_non_identification_with_unobserved_confounder():
    g = ce.build_graph("t", "y", [], edges=[["u", "t"], ["u", "y"], ["t", "y"]], columns=["t", "y"], latent=["u"])
    assert not g["identified"] and any("NOT identified" in w for w in g["warnings"])


def test_suggestions_find_the_real_confounders():
    df = sim_continuous()
    df["noise"] = np.random.default_rng(1).normal(size=len(df))
    s = ce.suggest_variables(df, "t", "y")
    cols = [c["column"] for c in s["confounders"]]
    assert "x1" in cols and "noise" not in cols and "t" in s["treatment_candidates"]


# ------------------------------------------------------------ competing hypotheses (the CausalMind core idea)
def test_hypotheses_reject_spurious_driver_and_support_real_one():
    rng = np.random.default_rng(0)
    n = 8000
    seg = rng.normal(size=n)
    defect = (rng.random(n) < 0.25).astype(int)
    tickets = rng.poisson(np.exp(-1.2 + 1.8 * defect))
    slow = (rng.random(n) < 1 / (1 + np.exp(-(-1.5 + 1.0 * tickets)))).astype(int)    # slow support has NO effect on churn
    churn = (rng.random(n) < 1 / (1 + np.exp(-(-2.2 + 1.0 * defect + 0.3 * seg)))).astype(int)
    df = pd.DataFrame({"churn": churn, "defect": defect, "slow_support": slow, "tickets": tickets, "seg": seg})
    raw_gap = df[df.slow_support == 1].churn.mean() - df[df.slow_support == 0].churn.mean()
    assert raw_gap > 0.015     # looks harmful in raw data: above the engine's own 1.5-pt materiality threshold
    res = ce.rank_hypotheses(df, "churn", ["defect", "slow_support"], ["seg", "tickets"], n_boot=40)
    v = {h["candidate"]: h for h in res["hypotheses"]}
    assert v["defect"]["verdict"] == "SUPPORTED"
    assert v["slow_support"]["verdict"] in ("REJECTED", "MINOR", "NO EVIDENCE") and res["hypotheses"][0]["candidate"] == "defect"


# ------------------------------------------------------------ counterfactuals
def test_counterfactual_effect_matches_truth_and_has_interval():
    df = sim_continuous(3000, seed=4)
    D = cm.prepare(df, "t", "y", ["x1", "x2"])
    out = cm.counterfactual(D, df[["x1", "x2"]].head(3), ["x1", "x2"], n_boot=30)
    for r in out["rows"]:
        assert abs(r["effect"] - 2.0) < 0.3 and r["effect_lo"] < r["effect"] < r["effect_hi"]
        assert r["y_if_treated"] - r["y_if_untreated"] == pytest.approx(r["effect"])
    assert out["aggregate"]["avoided_or_added"] == pytest.approx(2.0, abs=0.3)


# ------------------------------------------------------------ API end to end
def test_api_full_causal_analysis_and_counterfactual_and_assumptions(client, proj):
    ds = upload(client, proj["h"], proj["org"], proj["project"], sim_continuous(2500, seed=6)).json()["id"]
    r = client.post(f"{base(proj)}/datasets/{ds}/causal/analyze", headers=proj["h"],
                    json={"treatment": "t", "outcome": "y", "covariates": ["x1", "x2", "seg"], "n_boot": 30})
    assert r.status_code == 201, r.text
    res = r.json()
    assert abs(res["methods"][3]["ate"]["point"] - 2.0) < 0.25 and res["outcome_type"] == "continuous"
    assert {m["method"] for m in res["methods"]} == set(cm.METHODS)
    assert res["verdict"]["significant"] and "forest" in res["figures"] and res["overlap"]["ok"]
    assert {a["id"] for a in res["assumptions"]} >= {"unconfoundedness", "overlap", "sutva"}
    aid = res["analysis_id"]
    cf = client.post(f"{base(proj)}/analyses/{aid}/counterfactual", json={"n_boot": 20}, headers=proj["h"])
    assert cf.status_code == 200 and abs(cf.json()["rows"][0]["effect"] - 2.0) < 0.4
    # record judgement on an untestable assumption; refuse to override a testable one
    ok = client.patch(f"{base(proj)}/analyses/{aid}/assumptions/sutva", json={"status": "justified", "note": "independent customers"}, headers=proj["h"])
    assert ok.status_code == 200 and ok.json()["status"] == "justified"
    assert client.patch(f"{base(proj)}/analyses/{aid}/assumptions/overlap", json={"status": "justified"}, headers=proj["h"]).status_code == 400
    stored = client.get(f"{base(proj)}/analyses/{aid}", headers=proj["h"]).json()
    assert [a for a in stored["result"]["assumptions"] if a["id"] == "sutva"][0]["note"] == "independent customers"


def test_api_validation_and_isolation(client, proj):
    ds = upload(client, proj["h"], proj["org"], proj["project"], sim_continuous(1500)).json()["id"]
    bad = client.post(f"{base(proj)}/datasets/{ds}/causal/analyze", json={"treatment": "x1", "outcome": "y", "covariates": []}, headers=proj["h"])
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "not_binary"
    assert client.post(f"{base(proj)}/datasets/{ds}/causal/analyze", json={"treatment": "t", "outcome": "y", "methods": ["magic"]}, headers=proj["h"]).json()["error"]["code"] == "unknown_method"
    assert client.post(f"{base(proj)}/datasets/{ds}/causal/analyze", json={"treatment": "t", "outcome": "nope"}, headers=proj["h"]).json()["error"]["code"] == "unknown_column"
    cyc = client.post(f"{base(proj)}/datasets/{ds}/causal/graph", headers=proj["h"],
                      json={"treatment": "t", "outcome": "y", "edges": [["t", "y"], ["y", "x1"], ["x1", "t"]]})
    assert cyc.status_code == 400 and cyc.json()["error"]["code"] == "cyclic_graph"
    hb, org_b = register(client, "b@x.com", "B", "OrgB")
    assert client.post(f"/api/v1/orgs/{org_b}/datasets/{ds}/causal/analyze", json={"treatment": "t", "outcome": "y"}, headers=hb).status_code == 404


def test_api_did_and_iv_through_analyze(client, proj):
    d = sim_did()
    ds = upload(client, proj["h"], proj["org"], proj["project"], d).json()["id"]
    r = client.post(f"{base(proj)}/datasets/{ds}/causal/analyze", headers=proj["h"], json={
        "treatment": "group", "outcome": "y", "covariates": ["period"], "n_boot": 0, "cate": False,
        "did": {"group": "group", "post": "post", "time": "period", "unit": "unit"}})
    assert r.status_code == 201, r.text
    assert abs(r.json()["did"]["att"] - 1.5) < 0.2
