import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]
_tmp = tempfile.mkdtemp(prefix="cm_test_")
os.environ.update({"CM_DATABASE_URL": os.environ.get("CM_TEST_DATABASE_URL") or f"sqlite:///{_tmp}/test.db", "CM_STORAGE_DIR": f"{_tmp}/storage",
                   "CM_ENVIRONMENT": "test", "CM_RATE_LIMIT_PER_MINUTE": "100000", "CM_AUTH_RATE_LIMIT_PER_MINUTE": "100000",
                   "CM_ANTHROPIC_API_KEY": ""})

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.db.session import Base, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.core.security import limiter  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_db():
    import logging
    logging.disable(logging.CRITICAL)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    limiter.reset()
    yield


@pytest.fixture
def client():
    return TestClient(app)


def register(client, email="a@x.com", name="Alice", org="Acme"):
    r = client.post("/api/v1/auth/register", json={"email": email, "password": "password123", "full_name": name,
                                                    "organization_name": org})
    assert r.status_code == 201, r.text
    h = {"Authorization": f"Bearer {r.json()['access_token']}"}
    orgs = client.get("/api/v1/users/me/organizations", headers=h).json()
    return h, orgs[0]["id"]


@pytest.fixture
def user(client):
    h, org_id = register(client)
    return {"h": h, "org": org_id}
