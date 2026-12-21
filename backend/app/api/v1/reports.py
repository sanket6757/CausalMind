from fastapi import APIRouter, Depends
from fastapi.responses import Response

from ...core.errors import AppError, NotFound
from ...models import Report, ReportSchedule
from ...services import reports as rp
from ...services.common import audit, get_project
from ..deps import Ctx, admin, analyst, org_ctx

router = APIRouter(prefix="/orgs/{org_id}", tags=["reports"])


def _r(ctx, rid) -> Report:
    r = ctx.db.query(Report).filter_by(id=rid, org_id=ctx.org.id).one_or_none()
    if not r:
        raise NotFound("Report not found")
    return r


def out(r, full=False):
    d = {"id": r.id, "project_id": r.project_id, "title": r.title, "kind": r.kind, "created_at": r.created_at}
    if full:
        d["content"] = r.content
    return d


@router.post("/projects/{project_id}/reports", status_code=201)
def create(project_id: int, body: dict | None = None, ctx: Ctx = Depends(analyst)):
    get_project(ctx.db, ctx.org.id, project_id)
    title = (body or {}).get("title") or "Project summary"
    r = Report(org_id=ctx.org.id, project_id=project_id, title=title, content=rp.build_content(ctx.db, ctx.org.id, project_id), created_by=ctx.user.id)
    ctx.db.add(r)
    audit(ctx.db, ctx.org.id, ctx.user.id, "report.create", "report", None, {"title": title})
    ctx.db.commit()
    return out(r, True)


@router.get("/projects/{project_id}/reports")
def list_(project_id: int, ctx: Ctx = Depends(org_ctx)):
    get_project(ctx.db, ctx.org.id, project_id)
    return [out(r) for r in ctx.db.query(Report).filter_by(org_id=ctx.org.id, project_id=project_id).order_by(Report.id.desc())]


@router.get("/reports/{rid}")
def get(rid: int, ctx: Ctx = Depends(org_ctx)):
    return out(_r(ctx, rid), True)


@router.get("/reports/{rid}/export")
def export(rid: int, format: str = "html", ctx: Ctx = Depends(org_ctx)):
    r = _r(ctx, rid)
    if format == "html":
        return Response(rp.to_html(r.title, r.content), media_type="text/html")
    if format == "csv":
        return Response(rp.to_csv(r.content), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="report-{r.id}.csv"'})
    raise AppError("format must be html or csv (PDF: print the HTML export)", code="bad_format")


@router.delete("/reports/{rid}", status_code=204)
def delete(rid: int, ctx: Ctx = Depends(analyst)):
    ctx.db.delete(_r(ctx, rid))
    ctx.db.commit()


@router.post("/projects/{project_id}/report-schedules", status_code=201)
def schedule(project_id: int, body: dict, ctx: Ctx = Depends(admin)):
    get_project(ctx.db, ctx.org.id, project_id)
    hrs = int(body.get("every_hours", 24))
    if not 1 <= hrs <= 24 * 90:
        raise AppError("every_hours must be 1..2160", code="bad_input")
    rec = [x for x in body.get("recipients", []) if isinstance(x, str) and "@" in x]
    s = ReportSchedule(org_id=ctx.org.id, project_id=project_id, title=body.get("title", "Scheduled summary"), every_hours=hrs, recipients=rec)
    ctx.db.add(s)
    ctx.db.commit()
    return {"id": s.id, "every_hours": s.every_hours, "recipients": s.recipients, "active": s.active}


@router.get("/projects/{project_id}/report-schedules")
def schedules(project_id: int, ctx: Ctx = Depends(org_ctx)):
    return [{"id": s.id, "title": s.title, "every_hours": s.every_hours, "recipients": s.recipients, "active": s.active, "last_run_at": s.last_run_at}
            for s in ctx.db.query(ReportSchedule).filter_by(org_id=ctx.org.id, project_id=project_id)]


@router.delete("/report-schedules/{sid}", status_code=204)
def del_schedule(sid: int, ctx: Ctx = Depends(admin)):
    s = ctx.db.query(ReportSchedule).filter_by(id=sid, org_id=ctx.org.id).one_or_none()
    if not s:
        raise NotFound("Schedule not found")
    ctx.db.delete(s)
    ctx.db.commit()
