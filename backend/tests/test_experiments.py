import numpy as np
import pytest
from scipy import stats

from conftest import register
from test_data_engine import upload
from test_causal_engine import proj, base, sim_binary
from app.services import experiments as ex


# ------------------------------------------------------------ statistics vs reference formulas
def test_sample_size_binary_matches_textbook_and_simulation():
    r = ex.sample_size_binary(0.10, 0.02)           # 10% -> 12%: classical answer ~3841 per arm
    assert 3800 <= r["n_per_control"] <= 3900
    rng = np.random.default_rng(0)
    n, hits, reps = r["n_per_control"], 0, 400
    for _ in range(reps):
        a, b = rng.binomial(n, 0.10), rng.binomial(n, 0.12)
        res = ex.analyse("binary", [{"name": "c", "weight": 1, "is_control": True}, {"name": "t", "weight": 1, "is_control": False}],
                         [{"group": "c", "n": n, "successes": int(a)}, {"group": "t", "n": n, "successes": int(b)}])
        hits += res["comparisons"][0]["significant"]
    assert 0.74 <= hits / reps <= 0.86              # nominal power 0.80


def test_sample_size_continuous_formula():
    r = ex.sample_size_continuous(sd=10, mde=2)     # 2*(1.96+0.8416)^2*25 = 392.4
    assert r["n_per_control"] == 393


def test_type_one_error_is_controlled():
    rng = np.random.default_rng(1)
    g = [{"name": "c", "weight": 1, "is_control": True}, {"name": "t", "weight": 1, "is_control": False}]
    fp, reps = 0, 600
    for _ in range(reps):
        x, y = rng.normal(0, 1, 200), rng.normal(0, 1, 200)
        res = ex.analyse("continuous", g, [{"group": "c", "n": 200, "sum": x.sum(), "sum_sq": (x ** 2).sum()},
                                           {"group": "t", "n": 200, "sum": y.sum(), "sum_sq": (y ** 2).sum()}])
        fp += res["comparisons"][0]["significant"]
    assert 0.02 <= fp / reps <= 0.085


def test_welch_matches_scipy():
    rng = np.random.default_rng(2)
    x, y = rng.normal(0, 1, 120), rng.normal(0.3, 2, 90)
    g = [{"name": "c", "weight": 1, "is_control": True}, {"name": "t", "weight": 1, "is_control": False}]
    c = ex.analyse("continuous", g, [{"group": "c", "n": 120, "sum": x.sum(), "sum_sq": (x ** 2).sum()},
                                     {"group": "t", "n": 90, "sum": y.sum(), "sum_sq": (y ** 2).sum()}])["comparisons"][0]
    ref = stats.ttest_ind(y, x, equal_var=False)
    assert c["p_value"] == pytest.approx(ref.pvalue, rel=1e-3)


def test_srm_and_peeking_warning_and_holm():
    g = [{"name": "c", "weight": 1, "is_control": True}, {"name": "t", "weight": 1, "is_control": False}]
    res = ex.analyse("binary", g, [{"group": "c", "n": 5000, "successes": 500}, {"group": "t", "n": 4000, "successes": 400}], planned_n_per_group=6000)
    assert res["srm"]["mismatch"] and res["warnings"]
    g3 = g + [{"name": "t2", "weight": 1, "is_control": False}]
    res = ex.analyse("binary", g3, [{"group": "c", "n": 1000, "successes": 100}, {"group": "t", "n": 1000, "successes": 130},
                                    {"group": "t2", "n": 1000, "successes": 125}])
    assert all("p_value_holm" in c for c in res["comparisons"]) and all(c["p_value_holm"] >= c["p_value"] for c in res["comparisons"])


def test_assignment_is_stable_and_balanced():
    g = [{"name": "c", "weight": 1}, {"name": "t", "weight": 3}]
    a = [ex.assign(str(i), 7, g) for i in range(20000)]
    assert a == [ex.assign(str(i), 7, g) for i in range(20000)]
    assert abs(a.count("t") / len(a) - 0.75) < 0.01
    assert [ex.assign(str(i), 8, g) for i in range(50)] != a[:50]     # salted per experiment


def test_belief_update_flags_failed_prediction():
    u = ex.update_belief(0.05, 0.02, 0.0, 0.01, breakeven=0.02)
    assert not u["prediction_held"] and u["decision"] in ("GO", "NO-GO") and "too high" in u["message"]
    u2 = ex.update_belief(0.05, 0.02, 0.05, 0.01, breakeven=0.02)
    assert u2["prediction_held"] and u2["decision"] == "GO"


def test_whatif_monte_carlo_sanity():
    r = ex.whatif(effect=0.05, se=0.01, population=10000, exposed_share=0.3, efficacy=0.8, cost_per_unit=10, value_per_outcome=1000)
    assert r["avoided_outcomes"]["mean"] == pytest.approx(0.05 * 0.8 * 3000, rel=0.02)
    assert r["net_value"]["mean"] == pytest.approx(120 * 1000 - 30000, rel=0.03) and r["p_positive_roi"] > 0.99
    r0 = ex.whatif(effect=0.001, se=0.01, population=10000, exposed_share=1, efficacy=1, cost_per_unit=50, value_per_outcome=1000)
    assert r0["p_positive_roi"] < 0.01


# ------------------------------------------------------------ API
def test_api_flow_prediction_vs_observation_and_isolation(client, proj):
    b = base(proj)
    df, ate, att = sim_binary(8000, seed=3)
    ds = upload(client, proj["h"], proj["org"], proj["project"], df).json()["id"]
    an = client.post(f"{b}/datasets/{ds}/causal/analyze", headers=proj["h"], json={"treatment": "t", "outcome": "y", "covariates": ["x"], "n_boot": 30}).json()
    r = client.post(f"{b}/projects/{proj['project']}/interventions", headers=proj["h"], json={
        "name": "Fix", "treatment": "t", "cost_per_unit": 5, "efficacy": 0.8, "value_per_outcome": 500, "from_analysis_id": an["analysis_id"]})
    assert r.status_code == 201, r.text
    iv = r.json()
    assert iv["predicted_effect"] is not None and iv["economics"]["breakeven_effect"] == pytest.approx(5 / (0.8 * 500))
    plan = client.post(f"{b}/projects/{proj['project']}/interventions/plan", headers=proj["h"]).json()
    assert plan["ranked"][0]["id"] == iv["id"]

    wi = client.post(f"{b}/analyses/{an['analysis_id']}/whatif", headers=proj["h"], json={"scenarios": [
        {"name": "all", "population": 10000, "exposed_share": 0.5, "efficacy": 0.8, "cost_per_unit": 5, "value_per_outcome": 500},
        {"name": "half", "population": 10000, "exposed_share": 0.25, "efficacy": 0.8, "cost_per_unit": 5, "value_per_outcome": 500}]})
    assert wi.status_code == 200, wi.text
    assert len(wi.json()["scenarios"]) == 2

    ss = client.post(f"{b}/experiments/sample-size", headers=proj["h"], json={"baseline": 0.1, "mde": 0.02}).json()
    assert ss["n_per_control"] > 3000
    e = client.post(f"{b}/projects/{proj['project']}/experiments", headers=proj["h"], json={
        "name": "pilot", "intervention_id": iv["id"], "baseline": 0.1, "mde": 0.02}).json()
    assert e["design"]["n_per_control"] > 3000
    assert client.post(f"{b}/experiments/{e['id']}/start", headers=proj["h"]).json()["status"] == "running"
    bad = client.post(f"{b}/experiments/{e['id']}/observations", headers=proj["h"], json={"rows": [{"group": "zzz", "n": 5, "successes": 1}]})
    assert bad.status_code == 400
    assert client.post(f"{b}/experiments/{e['id']}/observations", headers=proj["h"],
                       json={"rows": [{"group": "control", "n": 4000, "successes": 400}, {"group": "treatment", "n": 4000, "successes": 400}]}).status_code == 200
    out = client.post(f"{b}/experiments/{e['id']}/analyze", headers=proj["h"], json={}).json()
    assert not out["result"]["comparisons"][0]["significant"] and out["result"]["srm"]["mismatch"] is False
    assert out["predicted_vs_observed"]["posterior_mean"] < iv["predicted_effect"]     # a null pilot pulls the belief down

    hb, org_b = register(client, "b@x.com", "B", "OrgB")
    assert client.get(f"/api/v1/orgs/{org_b}/experiments/{e['id']}", headers=hb).status_code == 404
    assert client.get(f"/api/v1/orgs/{org_b}/interventions/{iv['id']}", headers=hb).status_code == 404


def test_api_whatif_model_and_validation(client, proj):
    b = base(proj)
    assert client.post(f"{b}/projects/{proj['project']}/experiments", headers=proj["h"], json={"name": "x", "groups": [{"name": "a"}, {"name": "a"}]}).status_code == 400
    assert client.post(f"{b}/projects/{proj['project']}/experiments", headers=proj["h"], json={"name": "x", "groups": [{"name": "a"}]}).status_code == 400
    assert client.post(f"{b}/projects/{proj['project']}/interventions", headers=proj["h"], json={"name": "n"}).status_code == 400


def test_reports_export_schedule_and_worker_import(client, proj, db_session=None):
    b = base(proj)
    df, *_ = sim_binary(3000, seed=5)
    ds = upload(client, proj["h"], proj["org"], proj["project"], df).json()["id"]
    client.post(f"{b}/datasets/{ds}/causal/analyze", headers=proj["h"], json={"treatment": "t", "outcome": "y", "covariates": ["x"], "n_boot": 20})
    r = client.post(f"{b}/projects/{proj['project']}/reports", headers=proj["h"], json={"title": "<b>Q</b>"})
    assert r.status_code == 201 and r.json()["content"]["findings"]
    rid = r.json()["id"]
    h = client.get(f"{b}/reports/{rid}/export?format=html", headers=proj["h"]).text
    assert "&lt;b&gt;Q" in h and "<b>Q</b>" not in h                  # titles are escaped
    assert client.get(f"{b}/reports/{rid}/export?format=csv", headers=proj["h"]).text.startswith("type,name")
    assert client.get(f"{b}/reports/{rid}/export?format=pdf", headers=proj["h"]).status_code == 400
    s = client.post(f"{b}/projects/{proj['project']}/report-schedules", headers=proj["h"], json={"every_hours": 1, "recipients": ["a@b.co", "bad"]})
    assert s.status_code == 201 and s.json()["recipients"] == ["a@b.co"]
    from app.db.session import SessionLocal
    from app.services.reports import run_due_schedules
    with SessionLocal() as db:
        assert run_due_schedules(db) == 1
        assert run_due_schedules(db) == 0                              # not due again within the hour
    assert len(client.get(f"{b}/projects/{proj['project']}/reports", headers=proj["h"]).json()) == 2
    import app.worker  # noqa: F401  (imports cleanly; Celery path itself untested without Redis)
