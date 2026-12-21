import logging
import re
import smtplib
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

from sqlalchemy import func
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..core.errors import NotFound, QuotaExceeded
from ..models import PLANS, AuditLog, EmailOutbox, Notification, Project, UsageEvent

log = logging.getLogger("causalmind")


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "org"


def audit(db: Session, org_id, user_id, action, entity="", entity_id=None, detail=None):
    db.add(AuditLog(org_id=org_id, user_id=user_id, action=action, entity=entity, entity_id=entity_id, detail=detail or {}))


def record_usage(db: Session, org_id, user_id, kind, amount=1):
    db.add(UsageEvent(org_id=org_id, user_id=user_id, kind=kind, amount=amount))


def usage_since(db: Session, org_id, kind, since) -> int:
    q = db.query(func.coalesce(func.sum(UsageEvent.amount), 0)).filter(
        UsageEvent.org_id == org_id, UsageEvent.kind == kind, UsageEvent.created_at >= since)
    return int(q.scalar() or 0)


def check_quota(db: Session, org, kind: str, limit_key: str, period: timedelta, extra: int = 1):
    limit = PLANS.get(org.plan, PLANS["free"])[limit_key]
    used = usage_since(db, org.id, kind, datetime.now(timezone.utc) - period)
    if used + extra > limit:
        raise QuotaExceeded(f"Plan '{org.plan}' limit reached for {limit_key} ({used}/{limit}). Upgrade to continue.")


def get_project(db: Session, ctx_org_id: int, project_id: int) -> Project:
    p = db.query(Project).filter_by(id=project_id, org_id=ctx_org_id).one_or_none()
    if not p:
        raise NotFound("Project not found")
    return p


def notify(db: Session, user_id, org_id, title, body="", email_to: str | None = None):
    db.add(Notification(user_id=user_id, org_id=org_id, title=title, body=body))
    if email_to:
        send_email(db, email_to, title, body)


def send_email(db: Session, to: str, subject: str, body: str):
    """Queue in the outbox; deliver via SMTP when configured, otherwise leave it in the outbox (dev)."""
    s = get_settings()
    row = EmailOutbox(to=to, subject=subject, body=body)
    db.add(row)
    if s.smtp_host:
        try:
            msg = EmailMessage()
            msg["From"], msg["To"], msg["Subject"] = s.mail_from, to, subject
            msg.set_content(body)
            with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=10) as smtp:
                smtp.starttls()
                if s.smtp_user:
                    smtp.login(s.smtp_user, s.smtp_password or "")
                smtp.send_message(msg)
            row.sent = True
        except Exception as e:  # never fail the request because mail failed
            row.error = str(e)[:500]
            log.warning("email failed: %s", e)
