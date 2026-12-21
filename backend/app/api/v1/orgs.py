import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from ...db.session import get_db

from ...core.errors import AppError, Conflict, NotFound
from ...models import PLANS, AuditLog, Invitation, Membership, Organization, UsageEvent, User
from ...schemas import InviteIn, MemberOut, OrgCreate, OrgOut, OrgUpdate, OrgWithRole, ProjectIn, ProjectOut, RoleChange
from ...services.common import audit, notify, send_email, slugify, usage_since
from ..deps import Ctx, admin, analyst, current_user, org_ctx, owner

router = APIRouter(prefix="/orgs", tags=["organizations"])


@router.post("", response_model=OrgWithRole, status_code=201)
def create_org(body: OrgCreate, user: User = Depends(current_user), db: Session = Depends(get_db)):
    base, slug, i = slugify(body.name), slugify(body.name), 1
    while db.query(Organization).filter_by(slug=slug).first():
        i += 1
        slug = f"{base}-{i}"
    org = Organization(name=body.name, slug=slug)
    db.add(org)
    db.flush()
    db.add(Membership(user_id=user.id, org_id=org.id, role="owner"))
    audit(db, org.id, user.id, "org.create", "organization", org.id)
    db.commit()
    return OrgWithRole(id=org.id, name=org.name, slug=org.slug, plan=org.plan, settings=org.settings, role="owner")


@router.get("/{org_id}", response_model=OrgWithRole)
def get_org(ctx: Ctx = Depends(org_ctx)):
    o = ctx.org
    return OrgWithRole(id=o.id, name=o.name, slug=o.slug, plan=o.plan, settings=o.settings, role=ctx.role)


@router.patch("/{org_id}", response_model=OrgOut)
def update_org(body: OrgUpdate, ctx: Ctx = Depends(admin)):
    data = body.model_dump(exclude_unset=True)
    if "plan" in data:
        ctx.require("owner")      # plan changes are an owner action (billing integration hooks in here)
    for k, v in data.items():
        setattr(ctx.org, k, v)
    audit(ctx.db, ctx.org.id, ctx.user.id, "org.update", "organization", ctx.org.id, data)
    ctx.db.commit()
    return ctx.org


@router.get("/{org_id}/members", response_model=list[MemberOut])
def members(ctx: Ctx = Depends(org_ctx)):
    return [MemberOut(user_id=m.user.id, email=m.user.email, full_name=m.user.full_name, role=m.role)
            for m in ctx.db.query(Membership).filter_by(org_id=ctx.org.id).all()]


@router.patch("/{org_id}/members/{user_id}", response_model=MemberOut)
def change_role(user_id: int, body: RoleChange, ctx: Ctx = Depends(admin)):
    m = ctx.db.query(Membership).filter_by(org_id=ctx.org.id, user_id=user_id).one_or_none()
    if not m:
        raise NotFound("Member not found")
    if body.role == "owner" or m.role == "owner":
        ctx.require("owner")
    if m.role == "owner":
        owners = ctx.db.query(Membership).filter_by(org_id=ctx.org.id, role="owner").count()
        if owners <= 1 and body.role != "owner":
            raise Conflict("An organization must keep at least one owner")
    m.role = body.role
    audit(ctx.db, ctx.org.id, ctx.user.id, "member.role", "membership", m.id, {"role": body.role})
    ctx.db.commit()
    return MemberOut(user_id=m.user.id, email=m.user.email, full_name=m.user.full_name, role=m.role)


@router.delete("/{org_id}/members/{user_id}", status_code=204)
def remove_member(user_id: int, ctx: Ctx = Depends(admin)):
    m = ctx.db.query(Membership).filter_by(org_id=ctx.org.id, user_id=user_id).one_or_none()
    if not m:
        raise NotFound("Member not found")
    if m.role == "owner":
        ctx.require("owner")
        if ctx.db.query(Membership).filter_by(org_id=ctx.org.id, role="owner").count() <= 1:
            raise Conflict("An organization must keep at least one owner")
    ctx.db.delete(m)
    audit(ctx.db, ctx.org.id, ctx.user.id, "member.remove", "membership", m.id)
    ctx.db.commit()


@router.post("/{org_id}/invitations", status_code=201)
def invite(body: InviteIn, ctx: Ctx = Depends(admin)):
    if body.role == "admin":
        ctx.require("owner")
    token = secrets.token_urlsafe(24)
    inv = Invitation(org_id=ctx.org.id, email=body.email.lower(), role=body.role, token=token,
                     expires_at=datetime.now(timezone.utc) + timedelta(days=7))
    ctx.db.add(inv)
    send_email(ctx.db, body.email, f"You're invited to {ctx.org.name} on CausalMind",
               f"{ctx.user.full_name or ctx.user.email} invited you as {body.role}. Accept with token: {token}")
    existing = ctx.db.query(User).filter_by(email=body.email.lower()).first()
    if existing:
        notify(ctx.db, existing.id, ctx.org.id, f"Invitation to {ctx.org.name}", f"Role: {body.role}. Token: {token}")
    audit(ctx.db, ctx.org.id, ctx.user.id, "invitation.create", "invitation", None, {"email": body.email, "role": body.role})
    ctx.db.commit()
    return {"id": inv.id, "email": inv.email, "role": inv.role, "token": token, "expires_at": inv.expires_at}


@router.get("/{org_id}/usage")
def usage(ctx: Ctx = Depends(org_ctx)):
    db, now = ctx.db, datetime.now(timezone.utc)
    limits = PLANS.get(ctx.org.plan, PLANS["free"])
    from ...models import Dataset
    return {
        "plan": ctx.org.plan, "limits": limits,
        "datasets": db.query(func.count(Dataset.id)).filter_by(org_id=ctx.org.id).scalar(),
        "models_this_month": usage_since(db, ctx.org.id, "model_train", now - timedelta(days=30)),
        "api_calls_today": usage_since(db, ctx.org.id, "api_call", now - timedelta(days=1)),
    }


@router.get("/{org_id}/audit-logs")
def audit_logs(limit: int = 100, ctx: Ctx = Depends(admin)):
    rows = ctx.db.query(AuditLog).filter_by(org_id=ctx.org.id).order_by(AuditLog.id.desc()).limit(min(limit, 500)).all()
    return [{"id": r.id, "user_id": r.user_id, "action": r.action, "entity": r.entity, "entity_id": r.entity_id,
             "detail": r.detail, "created_at": r.created_at} for r in rows]


# ---------------- projects ----------------
@router.post("/{org_id}/projects", response_model=ProjectOut, status_code=201)
def create_project(body: ProjectIn, ctx: Ctx = Depends(analyst)):
    from ...models import Project
    p = Project(org_id=ctx.org.id, name=body.name, description=body.description, created_by=ctx.user.id)
    ctx.db.add(p)
    ctx.db.flush()
    audit(ctx.db, ctx.org.id, ctx.user.id, "project.create", "project", p.id)
    ctx.db.commit()
    return p


@router.get("/{org_id}/projects", response_model=list[ProjectOut])
def list_projects(include_archived: bool = False, ctx: Ctx = Depends(org_ctx)):
    from ...models import Project
    q = ctx.db.query(Project).filter_by(org_id=ctx.org.id)
    if not include_archived:
        q = q.filter_by(archived=False)
    return q.order_by(Project.id.desc()).all()


@router.get("/{org_id}/projects/{project_id}", response_model=ProjectOut)
def get_project_(project_id: int, ctx: Ctx = Depends(org_ctx)):
    from ...services.common import get_project
    return get_project(ctx.db, ctx.org.id, project_id)


@router.patch("/{org_id}/projects/{project_id}", response_model=ProjectOut)
def update_project(project_id: int, body: ProjectIn, ctx: Ctx = Depends(analyst)):
    from ...services.common import get_project
    p = get_project(ctx.db, ctx.org.id, project_id)
    p.name, p.description = body.name, body.description
    audit(ctx.db, ctx.org.id, ctx.user.id, "project.update", "project", p.id)
    ctx.db.commit()
    return p


@router.delete("/{org_id}/projects/{project_id}", status_code=204)
def archive_project(project_id: int, ctx: Ctx = Depends(admin)):
    from ...services.common import get_project
    p = get_project(ctx.db, ctx.org.id, project_id)
    p.archived = True
    audit(ctx.db, ctx.org.id, ctx.user.id, "project.archive", "project", p.id)
    ctx.db.commit()
