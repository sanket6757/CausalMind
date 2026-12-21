"""Auth + tenant isolation. Every tenant route is nested under /orgs/{org_id}; the Ctx dependency
verifies membership and role, and routes MUST filter queries by ctx.org.id."""
from __future__ import annotations

from dataclasses import dataclass

import jwt
from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from ..core.errors import Forbidden, NotFound, Unauthorized
from ..core.security import decode_token
from ..db.session import get_db
from ..models import ROLES, Membership, Organization, User

bearer = HTTPBearer(auto_error=False)


def current_user(creds: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(get_db)) -> User:
    if not creds:
        raise Unauthorized("Missing bearer token")
    try:
        payload = decode_token(creds.credentials)
    except jwt.ExpiredSignatureError:
        raise Unauthorized("Token expired")
    except jwt.PyJWTError:
        raise Unauthorized("Invalid token")
    user = db.get(User, int(payload["sub"]))
    if not user or not user.is_active:
        raise Unauthorized("User not found or disabled")
    return user


@dataclass
class Ctx:
    user: User
    org: Organization
    membership: Membership
    db: Session

    @property
    def role(self) -> str:
        return self.membership.role

    def require(self, role: str):
        if ROLES[self.role] < ROLES[role]:
            raise Forbidden(f"Requires role '{role}' or higher (you are '{self.role}')")


def org_ctx(org_id: int, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)) -> Ctx:
    m = db.query(Membership).filter_by(user_id=user.id, org_id=org_id).one_or_none()
    # 404 (not 403) so tenants cannot probe for other organizations' existence
    if not m:
        raise NotFound("Organization not found")
    request.state.org_id = org_id
    request.state.user_id = user.id
    # per-organization API quota (subscription-ready): count + enforce daily limit
    from datetime import timedelta
    from ..services.common import check_quota, record_usage
    check_quota(db, m.org, "api_call", "api_calls_per_day", timedelta(days=1))
    record_usage(db, org_id, user.id, "api_call")
    db.commit()
    return Ctx(user, m.org, m, db)


def analyst(ctx: Ctx = Depends(org_ctx)) -> Ctx:
    ctx.require("analyst")
    return ctx


def admin(ctx: Ctx = Depends(org_ctx)) -> Ctx:
    ctx.require("admin")
    return ctx


def owner(ctx: Ctx = Depends(org_ctx)) -> Ctx:
    ctx.require("owner")
    return ctx
