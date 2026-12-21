import json

import httpx
import numpy as np
import pandas as pd
import pytest

from conftest import register
from test_data_engine import upload
from test_causal_engine import proj, base
from app.core.config import get_settings
from app.services import investigator as inv


def churn_data(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    vip = rng.random(n) < 0.4                                   # confounder: VIPs churn less and get the promo
    tenure = rng.normal(24, 8, n)
    late = (rng.random(n) < np.where(vip, 0.15, 0.35)).astype(int)         # true cause, +0.15
    promo = (rng.random(n) < np.where(vip, 0.7, 0.2)).astype(int)          # spurious: associated only through vip
    p = 0.30 - 0.12 * vip + 0.15 * late - 0.004 * (tenure - 24)
    churn = (rng.random(n) < np.clip(p, 0.01, 0.99)).astype(int)
    return pd.DataFrame({"customer_id": range(n), "vip": vip.astype(int), "tenure": tenure, "late_delivery": late, "promo_email": promo, "churn": churn})


def test_rule_based_finds_true_cause_rejects_spurious_and_passes_audit():
    r = inv.run_rule_based("Why is churn high?", churn_data(), [])
    txt = r["answer"]
    assert "late_delivery has a supported adjusted effect" in txt
    assert "promo_email does not survive adjustment" in txt or "promo_email shows no evidence" in txt
    assert r["unsupported"] == [], r["unsupported"]
    rc = next(e for e in r["evidence"] if e["tool"] == "rank_causes")
    late = next(h for h in rc["data"]["hypotheses"] if h["candidate"] == "late_delivery")
    assert abs(late["adjusted"] - 0.15) < 0.04
    assert rc["data"]["hypotheses"][0]["candidate"] == "late_delivery"


def test_audit_catches_fabricated_number_missing_citation_and_fake_reference():
    ev = [{"id": "E1", "tool": "t", "data": {"mean": 0.31, "n": 6000}}]
    ok = inv.audit_answer("Churn averages 31% [E1].", ev)
    assert ok[0]["status"] == "ok"
    bad = inv.audit_answer("Churn averages 45% [E1].", ev)
    assert bad[0]["status"] == "unsupported_number"
    assert inv.audit_answer("Churn fell by 12 points.", ev)[0]["status"] == "uncited"
    assert inv.audit_answer("Late delivery causes churn.", ev)[0]["status"] == "uncited"
    assert inv.audit_answer("It is 0.31 [E9].", ev)[0]["status"] == "fabricated_reference"


def test_retrieval_ranks_relevant_chunk_first():
    class D:  # minimal stand-in for the Document row
        def __init__(s, i, t, text): s.id, s.title, s.chunks = i, t, inv.chunk_text(text)
    docs = [D(1, "Refund policy", "Refunds are issued within 14 days of purchase for unused items. Contact billing."),
            D(2, "Delivery SLA", "Late delivery means shipment arrives more than 3 days after the promised date. Carriers are penalised.")]
    hits = inv.retrieve("what counts as late delivery", docs)
    assert hits and hits[0]["title"] == "Delivery SLA"
    assert inv.retrieve("zebra quantum", docs) == []


def test_llm_loop_with_mock_transport_and_audit(monkeypatch):
    monkeypatch.setenv("CM_ANTHROPIC_API_KEY", "test-key")
    get_settings.cache_clear()
    calls = []

    def handler(req: httpx.Request):
        body = json.loads(req.content)
        calls.append(body)
        assert req.headers["x-api-key"] == "test-key"
        if len(calls) == 1:
            return httpx.Response(200, json={"content": [{"type": "tool_use", "id": "u1", "name": "profile", "input": {"outcome": "churn"}}]})
        last = body["messages"][-1]["content"][0]
        assert last["type"] == "tool_result" and "evidence_id" in last["content"]
        return httpx.Response(200, json={"content": [{"type": "text", "text": "Churn rate is 99% [E1]."}]})
    try:
        r = inv.run_llm("what is churn?", churn_data(800), [], "churn", transport=httpx.MockTransport(handler))
    finally:
        monkeypatch.delenv("CM_ANTHROPIC_API_KEY")
        get_settings.cache_clear()
    assert r["engine"].startswith("llm:") and r["unsupported"][0]["status"] == "unsupported_number"   # the audit catches the model's wrong number


def test_llm_failure_falls_back(monkeypatch):
    monkeypatch.setenv("CM_ANTHROPIC_API_KEY", "k")
    get_settings.cache_clear()
    try:
        r = inv.investigate("Why is churn high?", churn_data(1500), [], None,
                            transport=httpx.MockTransport(lambda req: httpx.Response(500)))
    finally:
        monkeypatch.delenv("CM_ANTHROPIC_API_KEY")
        get_settings.cache_clear()
    assert r["engine"] == "rule-based" and r["steps"][0]["tool"] == "llm"


def test_api_documents_investigation_history_and_isolation(client, proj):
    b = base(proj)
    ds = upload(client, proj["h"], proj["org"], proj["project"], churn_data(3000, seed=2)).json()["id"]
    assert client.post(f"{b}/projects/{proj['project']}/documents", headers=proj["h"],
                       json={"title": "Delivery SLA", "text": "Late delivery is shipment more than 3 days after the promise."}).status_code == 201
    r = client.post(f"{b}/datasets/{ds}/investigate", headers=proj["h"], json={"question": "Why does churn happen with late delivery?"})
    assert r.status_code == 201, r.text
    j = r.json()
    assert j["engine"] == "rule-based" and j["unsupported"] == [] and "Delivery SLA" in j["answer"]
    assert client.get(f"{b}/projects/{proj['project']}/investigations", headers=proj["h"]).json()[0]["id"] == j["id"]
    assert client.post(f"{b}/datasets/{ds}/investigate", headers=proj["h"], json={"question": "x"}).status_code == 400
    hb, org_b = register(client, "b@x.com", "B", "OrgB")
    assert client.get(f"/api/v1/orgs/{org_b}/investigations/{j['id']}", headers=hb).status_code == 404
    assert client.post(f"/api/v1/orgs/{org_b}/datasets/{ds}/investigate", headers=hb, json={"question": "why is churn high"}).status_code == 404


def test_outcome_detection_uses_whole_words():
    df = pd.DataFrame({"t": [0, 1], "y": [1, 0], "churn_rate": [1, 2]})
    assert inv._find_outcome("What drives y?", df, None) == "y"
    assert inv._find_outcome("why is churn rate up", df, None) == "churn_rate"
    assert inv._find_outcome("what happened", df, None) is None
