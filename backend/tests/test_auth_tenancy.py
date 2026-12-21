from conftest import register


def test_register_login_me(client):
    h, org = register(client)
    assert client.get("/api/v1/users/me", headers=h).json()["email"] == "a@x.com"
    r = client.post("/api/v1/auth/login", json={"email": "A@x.com", "password": "password123"})
    assert r.status_code == 200
    assert client.post("/api/v1/auth/login", json={"email": "a@x.com", "password": "wrong-pass"}).status_code == 401


def test_duplicate_email_and_validation_errors(client):
    register(client)
    r = client.post("/api/v1/auth/register", json={"email": "a@x.com", "password": "password123"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "conflict"
    r = client.post("/api/v1/auth/register", json={"email": "bad", "password": "x"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"


def test_requires_auth(client):
    assert client.get("/api/v1/users/me").status_code == 401
    assert client.get("/api/v1/users/me", headers={"Authorization": "Bearer junk"}).status_code == 401


def test_tenant_isolation(client):
    ha, org_a = register(client, "a@x.com", "A", "OrgA")
    hb, org_b = register(client, "b@x.com", "B", "OrgB")
    pa = client.post(f"/api/v1/orgs/{org_a}/projects", json={"name": "secret"}, headers=ha).json()
    # B cannot see or touch A's org or project, and gets 404 (not 403) so existence isn't leaked
    assert client.get(f"/api/v1/orgs/{org_a}", headers=hb).status_code == 404
    assert client.get(f"/api/v1/orgs/{org_a}/projects", headers=hb).status_code == 404
    assert client.get(f"/api/v1/orgs/{org_a}/projects/{pa['id']}", headers=hb).status_code == 404
    # nor via their own org id
    assert client.get(f"/api/v1/orgs/{org_b}/projects/{pa['id']}", headers=hb).status_code == 404
    assert client.get(f"/api/v1/orgs/{org_b}/projects", headers=hb).json() == []


def test_rbac_roles_and_invitations(client):
    ho, org = register(client, "owner@x.com", "Owner", "Org")
    hv, _ = register(client, "viewer@x.com", "Viewer", "Other")
    inv = client.post(f"/api/v1/orgs/{org}/invitations", json={"email": "viewer@x.com", "role": "viewer"}, headers=ho)
    assert inv.status_code == 201
    token = inv.json()["token"]
    # wrong user can't accept someone else's invitation
    hx, _ = register(client, "x@x.com", "X", "XOrg")
    assert client.post(f"/api/v1/auth/accept-invitation/{token}", headers=hx).status_code == 403
    assert client.post(f"/api/v1/auth/accept-invitation/{token}", headers=hv).status_code == 200
    # viewer can read but not write
    assert client.get(f"/api/v1/orgs/{org}/projects", headers=hv).status_code == 200
    assert client.post(f"/api/v1/orgs/{org}/projects", json={"name": "p"}, headers=hv).status_code == 403
    assert client.get(f"/api/v1/orgs/{org}/audit-logs", headers=hv).status_code == 403
    # token is single use
    assert client.post(f"/api/v1/auth/accept-invitation/{token}", headers=hv).status_code == 404
    # promote to analyst -> can write
    members = client.get(f"/api/v1/orgs/{org}/members", headers=ho).json()
    vid = [m for m in members if m["email"] == "viewer@x.com"][0]["user_id"]
    assert client.patch(f"/api/v1/orgs/{org}/members/{vid}", json={"role": "analyst"}, headers=ho).status_code == 200
    assert client.post(f"/api/v1/orgs/{org}/projects", json={"name": "p"}, headers=hv).status_code == 201


def test_last_owner_protected(client):
    ho, org = register(client)
    me = client.get("/api/v1/users/me", headers=ho).json()["id"]
    assert client.patch(f"/api/v1/orgs/{org}/members/{me}", json={"role": "viewer"}, headers=ho).status_code == 409
    assert client.delete(f"/api/v1/orgs/{org}/members/{me}", headers=ho).status_code == 409


def test_password_hashed_and_change(client):
    h, _ = register(client)
    from app.db.session import SessionLocal
    from app.models import User
    with SessionLocal() as db:
        u = db.query(User).first()
        assert u.hashed_password.startswith("$2") and "password123" not in u.hashed_password
    assert client.post("/api/v1/users/me/password", json={"current_password": "nope", "new_password": "newpassword1"}, headers=h).status_code == 401
    assert client.post("/api/v1/users/me/password", json={"current_password": "password123", "new_password": "newpassword1"}, headers=h).status_code == 204
    assert client.post("/api/v1/auth/login", json={"email": "a@x.com", "password": "newpassword1"}).status_code == 200


def test_security_headers_and_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.headers["x-content-type-options"] == "nosniff" and "x-request-id" in r.headers


def test_sql_injection_attempt_is_inert(client):
    h, org = register(client)
    r = client.post(f"/api/v1/orgs/{org}/projects", json={"name": "x'); DROP TABLE users;--"}, headers=h)
    assert r.status_code == 201
    assert client.get("/api/v1/users/me", headers=h).status_code == 200
    assert client.post("/api/v1/auth/login", json={"email": "' OR 1=1 --", "password": "whatever1"}).status_code == 401


def test_api_quota_enforced(client):
    h, org = register(client)
    from app.db.session import SessionLocal
    from app.models import PLANS
    PLANS["free"]["api_calls_per_day"], old = 3, PLANS["free"]["api_calls_per_day"]
    try:
        codes = [client.get(f"/api/v1/orgs/{org}/projects", headers=h).status_code for _ in range(5)]
    finally:
        PLANS["free"]["api_calls_per_day"] = old
    assert codes[:3] == [200, 200, 200] and codes[3] == 429
