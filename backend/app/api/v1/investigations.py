from fastapi import APIRouter, Depends

from ...core.errors import AppError, NotFound
from ...models import Document, Investigation
from ...services import dataio, investigator as inv
from ...services.common import audit, get_project
from ..deps import Ctx, analyst, org_ctx
from .datasets import get_dataset

router = APIRouter(prefix="/orgs/{org_id}", tags=["investigations"])


def out(i: Investigation, full=True):
    d = {"id": i.id, "project_id": i.project_id, "dataset_id": i.dataset_id, "question": i.question, "engine": i.engine, "created_at": i.created_at}
    if full:
        d |= {"answer": i.answer, "steps": i.steps, "evidence": i.evidence, "claim_checks": i.claim_checks,
              "unsupported": [c for c in i.claim_checks if c["status"] != "ok"]}
    return d


@router.post("/projects/{project_id}/documents", status_code=201)
def add_doc(project_id: int, body: dict, ctx: Ctx = Depends(analyst)):
    get_project(ctx.db, ctx.org.id, project_id)
    text, title = (body.get("text") or "").strip(), (body.get("title") or "").strip()
    if not text or not title:
        raise AppError("'title' and 'text' are required", code="missing_fields")
    if len(text) > 200_000:
        raise AppError("Document too large (200k characters max)", code="too_large")
    d = Document(org_id=ctx.org.id, project_id=project_id, title=title[:255], text=text, chunks=inv.chunk_text(text))
    ctx.db.add(d)
    ctx.db.commit()
    return {"id": d.id, "title": d.title, "chunks": len(d.chunks)}


@router.get("/projects/{project_id}/documents")
def list_docs(project_id: int, ctx: Ctx = Depends(org_ctx)):
    get_project(ctx.db, ctx.org.id, project_id)
    return [{"id": d.id, "title": d.title, "chunks": len(d.chunks or [])} for d in ctx.db.query(Document).filter_by(org_id=ctx.org.id, project_id=project_id)]


@router.delete("/documents/{did}", status_code=204)
def del_doc(did: int, ctx: Ctx = Depends(analyst)):
    d = ctx.db.query(Document).filter_by(id=did, org_id=ctx.org.id).one_or_none()
    if not d:
        raise NotFound("Document not found")
    ctx.db.delete(d)
    ctx.db.commit()


@router.post("/projects/{project_id}/documents/search")
def search(project_id: int, body: dict, ctx: Ctx = Depends(org_ctx)):
    get_project(ctx.db, ctx.org.id, project_id)
    docs = ctx.db.query(Document).filter_by(org_id=ctx.org.id, project_id=project_id).all()
    return {"hits": inv.retrieve(body.get("query", ""), docs, k=int(body.get("k", 3)))}


@router.post("/datasets/{dataset_id}/investigate", status_code=201)
def investigate(dataset_id: int, body: dict, ctx: Ctx = Depends(analyst)):
    ds = get_dataset(ctx, dataset_id)
    q = (body.get("question") or "").strip()
    if len(q) < 5 or len(q) > 2000:
        raise AppError("Provide a question of 5 to 2000 characters", code="bad_question")
    df = dataio.load_df(ds)
    docs = ctx.db.query(Document).filter_by(org_id=ctx.org.id, project_id=ds.project_id).all()
    r = inv.investigate(q, df, docs, body.get("outcome"))
    row = Investigation(org_id=ctx.org.id, project_id=ds.project_id, dataset_id=ds.id, question=q, answer=r["answer"], steps=r["steps"],
                        evidence=r["evidence"], claim_checks=r["claim_checks"], engine=r["engine"], created_by=ctx.user.id)
    ctx.db.add(row)
    audit(ctx.db, ctx.org.id, ctx.user.id, "investigation.create", "investigation", None, {"engine": r["engine"]})
    ctx.db.commit()
    return out(row)


@router.get("/projects/{project_id}/investigations")
def history(project_id: int, ctx: Ctx = Depends(org_ctx)):
    get_project(ctx.db, ctx.org.id, project_id)
    return [out(i, False) for i in ctx.db.query(Investigation).filter_by(org_id=ctx.org.id, project_id=project_id).order_by(Investigation.id.desc())]


@router.get("/investigations/{iid}")
def get(iid: int, ctx: Ctx = Depends(org_ctx)):
    i = ctx.db.query(Investigation).filter_by(id=iid, org_id=ctx.org.id).one_or_none()
    if not i:
        raise NotFound("Investigation not found")
    return out(i)
