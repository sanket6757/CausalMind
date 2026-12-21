import time

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris

from conftest import register
from test_data_engine import messy, upload


@pytest.fixture
def proj(client, user):
    p = client.post(f"/api/v1/orgs/{user['org']}/projects", json={"name": "p"}, headers=user["h"]).json()
    return {**user, "project": p["id"]}


def ds_from(client, proj, df):
    return upload(client, proj["h"], proj["org"], proj["project"], df).json()["id"]


def base(proj):
    return f"/api/v1/orgs/{proj['org']}"


@pytest.fixture
def cancer(client, proj):
    d = load_breast_cancer(as_frame=True).frame.rename(columns=lambda c: c.replace(" ", "_"))
    return ds_from(client, proj, d)


def test_problem_detection(client, proj, cancer):
    r = client.post(f"{base(proj)}/datasets/{cancer}/ml/detect", json={"target": "target"}, headers=proj["h"]).json()
    assert r["task"] == "classification" and r["subtype"] == "binary" and len(r["suggested_features"]) == 25
    assert r["feature_selection"]["method"] == "mutual_information"
    assert client.post(f"{base(proj)}/datasets/{cancer}/ml/detect", json={}, headers=proj["h"]).json()["task"] == "clustering"


def test_classification_trains_compares_and_explains(client, proj, cancer):
    r = client.post(f"{base(proj)}/datasets/{cancer}/models", json={"target": "target", "name": "cancer"}, headers=proj["h"])
    assert r.status_code == 201, r.text
    m = r.json()
    assert m["task"] == "classification" and m["version"] == 1
    assert m["metrics"]["roc_auc"] > 0.95 and m["metrics"]["accuracy"] > 0.9
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        assert 0 <= m["metrics"][k] <= 1
    algos = {c["algorithm"] for c in m["comparison"]}
    assert algos == {"logistic_regression", "decision_tree", "random_forest", "gradient_boosting", "xgboost"}
    cvs = [c["cv_mean"] for c in m["comparison"]]
    assert cvs == sorted(cvs, reverse=True)                                # ranked best-first
    assert m["explanation"]["method"] == "shap" and len(m["explanation"]["importance"]) > 3
    assert m["explanation"]["baseline"]["majority_class_accuracy"] < m["metrics"]["accuracy"]


def test_versioning_predict_and_activate(client, proj, cancer):
    body = {"target": "target", "name": "cancer", "algorithms": ["logistic_regression"]}
    v1 = client.post(f"{base(proj)}/datasets/{cancer}/models", json=body, headers=proj["h"]).json()
    v2 = client.post(f"{base(proj)}/datasets/{cancer}/models", json=body, headers=proj["h"]).json()
    assert (v1["version"], v2["version"]) == (1, 2)
    listing = client.get(f"{base(proj)}/projects/{proj['project']}/models", headers=proj["h"]).json()
    assert {m["id"]: m["is_active"] for m in listing} == {v1["id"]: False, v2["id"]: True}
    client.post(f"{base(proj)}/models/{v1['id']}/activate", headers=proj["h"])
    assert client.get(f"{base(proj)}/models/{v1['id']}", headers=proj["h"]).json()["is_active"] is True
    # predictions use the saved artifact
    feats = client.get(f"{base(proj)}/models/{v2['id']}", headers=proj["h"]).json()["features"]
    X = load_breast_cancer(as_frame=True).frame.rename(columns=lambda c: c.replace(" ", "_"))
    rows = X[feats].head(40).to_dict("records")
    p = client.post(f"{base(proj)}/models/{v2['id']}/predict", json={"rows": rows}, headers=proj["h"]).json()["predictions"]
    acc = np.mean([int(x["prediction"]) == t for x, t in zip(p, X.target.head(40))])
    assert acc > 0.9 and abs(sum(p[0]["probabilities"].values()) - 1) < 1e-6
    bad = client.post(f"{base(proj)}/models/{v2['id']}/predict", json={"rows": [{"nope": 1}]}, headers=proj["h"])
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "missing_features"


def test_regression_beats_baseline_and_tuning(client, proj):
    d = load_diabetes(as_frame=True).frame
    ds = ds_from(client, proj, d)
    m = client.post(f"{base(proj)}/datasets/{ds}/models", json={"target": "target", "algorithms": ["ridge_regression", "random_forest"], "tune": True},
                    headers=proj["h"]).json()
    assert m["task"] == "regression"
    # equivalence with independent reference code on the identical split (random_state=0, 20% test): Ridge gets R2 ~= 0.34
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score
    Xtr, Xte, ytr, yte = train_test_split(d.drop(columns="target"), d.target, test_size=0.2, random_state=0)
    ref = r2_score(yte, Ridge(1.0).fit(Xtr, ytr).predict(Xte))
    assert abs(m["metrics"]["r2"] - ref) < 0.04 and m["metrics"]["r2"] > 0.25
    assert m["metrics"]["rmse"] < m["explanation"]["baseline"]["mean_predictor_rmse"]
    assert abs(m["metrics"]["rmse"] ** 2 - m["metrics"]["mse"]) < 1e-6
    assert all(c["cv_optimistic"] for c in m["comparison"]) and any(c["best_params"] for c in m["comparison"])


def test_models_tenant_isolated_and_rbac(client, proj, cancer):
    m = client.post(f"{base(proj)}/datasets/{cancer}/models", json={"target": "target", "algorithms": ["decision_tree"]}, headers=proj["h"]).json()
    hb, org_b = register(client, "b@x.com", "B", "OrgB")
    for path in (f"/orgs/{org_b}/models/{m['id']}", f"/orgs/{proj['org']}/models/{m['id']}"):
        assert client.get(f"/api/v1{path}", headers=hb).status_code == 404
    assert client.post(f"/api/v1/orgs/{org_b}/models/{m['id']}/predict", json={"rows": [{}]}, headers=hb).status_code == 404
    assert client.post(f"{base(proj)}/datasets/{cancer}/models", json={"target": "target"}, headers=hb).status_code in (403, 404)


def test_validation_errors(client, proj, cancer):
    r = client.post(f"{base(proj)}/datasets/{cancer}/models", json={"target": "nope"}, headers=proj["h"])
    assert r.status_code == 400 and r.json()["error"]["code"] == "unknown_column"
    r = client.post(f"{base(proj)}/datasets/{cancer}/models", json={}, headers=proj["h"])
    assert r.json()["error"]["code"] == "missing_target"
    r = client.post(f"{base(proj)}/datasets/{cancer}/models", json={"target": "target", "algorithms": ["magic"]}, headers=proj["h"])
    assert r.json()["error"]["code"] == "unknown_algorithm"


def test_clustering_on_iris(client, proj):
    iris = load_iris(as_frame=True).frame.drop(columns="target")
    ds = ds_from(client, proj, iris)
    r = client.post(f"{base(proj)}/datasets/{ds}/ml/cluster", json={"k": 3}, headers=proj["h"]).json()
    assert r["k"] == 3 and sum(c["size"] for c in r["clusters"]) == 150 and r["silhouette"] > 0.4
    auto = client.post(f"{base(proj)}/datasets/{ds}/ml/cluster", json={}, headers=proj["h"]).json()
    assert auto["k"] == 2                                              # silhouette is known to favour k=2 on iris


def test_anomaly_detection_finds_injected_outliers(client, proj):
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.normal(size=(500, 3)), columns=list("abc"))
    d.loc[[10, 200, 400]] = [[9, 9, 9], [-8, 8, -8], [10, -9, 9]]
    ds = ds_from(client, proj, d)
    r = client.post(f"{base(proj)}/datasets/{ds}/ml/anomalies", json={"contamination": 0.02}, headers=proj["h"]).json()
    assert {10, 200, 400} <= {t["row"] for t in r["top"][:5]}


def test_forecast_beats_naive_on_seasonal_series(client, proj):
    t = pd.date_range("2020-01-01", periods=60, freq="MS")
    y = 100 + 2 * np.arange(60) + 15 * np.sin(2 * np.pi * np.arange(60) / 12) + np.random.default_rng(0).normal(0, 2, 60)
    ds = ds_from(client, proj, pd.DataFrame({"month": t.astype(str), "sales": y}))
    r = client.post(f"{base(proj)}/datasets/{ds}/ml/forecast", json={"time_column": "month", "value_column": "sales", "horizon": 6},
                    headers=proj["h"]).json()
    assert r["backtest"]["beats_naive"] and len(r["forecast"]) == 6 and r["seasonal_periods"] == 12
    assert all(f["lo"] < f["v"] < f["hi"] for f in r["forecast"])
    assert r["forecast"][-1]["v"] > r["history"][-1]["v"] - 20           # trend continues upward


def test_async_job_completes_with_notification(client, proj, cancer):
    r = client.post(f"{base(proj)}/datasets/{cancer}/models?run_async=true",
                    json={"target": "target", "algorithms": ["logistic_regression"]}, headers=proj["h"])
    assert r.status_code == 201
    jid = r.json()["job"]["id"]
    for _ in range(100):
        j = client.get(f"{base(proj)}/jobs/{jid}", headers=proj["h"]).json()
        if j["status"] in ("done", "failed"):
            break
        time.sleep(0.2)
    assert j["status"] == "done", j
    assert client.get(f"{base(proj)}/models/{j['result']['model_id']}", headers=proj["h"]).status_code == 200
    notes = client.get("/api/v1/users/me/notifications", headers=proj["h"]).json()
    assert any("finished training" in n["title"] for n in notes)


def test_failed_job_reports_error_without_retry_for_validation(client, proj, cancer):
    r = client.post(f"{base(proj)}/datasets/{cancer}/models?run_async=true", json={"target": "nonexistent_col"}, headers=proj["h"])
    jid = r.json()["job"]["id"]
    for _ in range(50):
        j = client.get(f"{base(proj)}/jobs/{jid}", headers=proj["h"]).json()
        if j["status"] in ("done", "failed"):
            break
        time.sleep(0.2)
    assert j["status"] == "failed" and "nonexistent_col" in j["error"] and j["attempts"] == 1
