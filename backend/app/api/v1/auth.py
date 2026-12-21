import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from ...core.errors import AppError, Conflict, Forbidden, NotFound, Unauthorized
from ...core.security import create_token, hash_password, limiter, verify_password
from ...core.config import get_settings
from ...db.session import get_db
from ...models import Invitation, Membership, Organization, User
from ...schemas import LoginIn, OrgWithRole, PasswordChange, RegisterIn, TokenOut, UserOut, UserUpdate
from ...services.common import audit, notify, slugify
from ..deps import current_user

router = APIRouter(prefix="/auth", tags=["auth"])
users_router = APIRouter(prefix="/users", tags=["users"])


def _unique_slug(db, base):
    slug, i = slugify(base), 1
    while db.query(Organization).filter_by(slug=slug).first():
        i += 1
        slug = f"{slugify(base)}-{i}"
    return slug


@router.post("/register", response_model=TokenOut, status_code=201)
def register(body: RegisterIn, request: Request, db: Session = Depends(get_db)):
    _throttle(request, "register")
    email = body.email.lower()
    if db.query(User).filter_by(email=email).first():
        raise Conflict("Email already registered")
    user = User(email=email, full_name=body.full_name, hashed_password=hash_password(body.password))
    db.add(user)
    db.flush()
    org = Organization(name=body.organization_name or f"{body.full_name or email.split('@')[0]}'s workspace",
                       slug="x")
    org.slug = _unique_slug(db, org.name)
    db.add(org)
    db.flush()
    db.add(Membership(user_id=user.id, org_id=org.id, role="owner"))
    audit(db, org.id, user.id, "user.register", "user", user.id)
    db.commit()
    return TokenOut(access_token=create_token(user.id))


def _throttle(request: Request, name: str):
    ip = request.client.host if request.client else "?"
    if not limiter.allow(f"{name}:{ip}", get_settings().auth_rate_limit_per_minute):
        raise AppError("Too many attempts, slow down", status=429, code="rate_limited")


@router.post("/login", response_model=TokenOut)
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    _throttle(request, "login")
    user = db.query(User).filter_by(email=body.email.lower()).one_or_none()
    if not user or not verify_password(body.password, user.hashed_password) or not user.is_active:
        raise Unauthorized("Incorrect email or password")
    return TokenOut(access_token=create_token(user.id))


@router.post("/accept-invitation/{token}", response_model=OrgWithRole)
def accept_invitation(token: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    inv = db.query(Invitation).filter_by(token=token).one_or_none()
    if not inv or inv.accepted:
        raise NotFound("Invitation not found or already used")
    if inv.expires_at.replace(tzinfo=timezone.utc) < datetime.now(timezone.utc):
        raise AppError("Invitation expired", status=410, code="expired")
    if inv.email.lower() != user.email.lower():
        raise Forbidden("This invitation was issued to a different email address")
    if not db.query(Membership).filter_by(user_id=user.id, org_id=inv.org_id).first():
        db.add(Membership(user_id=user.id, org_id=inv.org_id, role=inv.role))
    inv.accepted = True
    audit(db, inv.org_id, user.id, "invitation.accept", "invitation", inv.id)
    db.commit()
    org = db.get(Organization, inv.org_id)
    return OrgWithRole(id=org.id, name=org.name, slug=org.slug, plan=org.plan, settings=org.settings, role=inv.role)


@users_router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)):
    return user


@users_router.patch("/me", response_model=UserOut)
def update_me(body: UserUpdate, user: User = Depends(current_user), db: Session = Depends(get_db)):
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(user, k, v)
    db.commit()
    return user


@users_router.post("/me/password", status_code=204)
def change_password(body: PasswordChange, user: User = Depends(current_user), db: Session = Depends(get_db)):
    if not verify_password(body.current_password, user.hashed_password):
        raise Unauthorized("Current password is incorrect")
    user.hashed_password = hash_password(body.new_password)
    db.commit()


@users_router.get("/me/organizations", response_model=list[OrgWithRole])
def my_orgs(user: User = Depends(current_user), db: Session = Depends(get_db)):
    ms = db.query(Membership).filter_by(user_id=user.id).all()
    return [OrgWithRole(id=m.org.id, name=m.org.name, slug=m.org.slug, plan=m.org.plan, settings=m.org.settings, role=m.role)
            for m in ms]


@users_router.get("/me/notifications")
def my_notifications(user: User = Depends(current_user), db: Session = Depends(get_db)):
    from ...models import Notification
    rows = db.query(Notification).filter_by(user_id=user.id).order_by(Notification.id.desc()).limit(50).all()
    return [{"id": n.id, "title": n.title, "body": n.body, "read": n.read, "created_at": n.created_at} for n in rows]


@users_router.post("/me/notifications/{nid}/read", status_code=204)
def read_notification(nid: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    from ...models import Notification
    n = db.query(Notification).filter_by(id=nid, user_id=user.id).one_or_none()
    if not n:
        raise NotFound("Notification not found")
    n.read = True
    db.commit()
