import io
import json
from datetime import timedelta

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import Response

from ...core.config import get_settings
from ...core.errors import AppError, NotFound
from ...models import PLANS, Analysis, Dataset
from ...services import dataio, eda, preprocess, profiling
from ...services.common import audit, check_quota, get_project, record_usage
from ..deps import Ctx, analyst, org_ctx

router = APIRouter(prefix="/orgs/{org_id}", tags=["datasets"])


def _ds_out(d: Dataset, detail=False):
    o = {"id": d.id, "project_id": d.project_id, "name": d.name, "original_filename": d.original_filename, "n_rows": d.n_rows,
         "n_cols": d.n_cols, "version": d.version, "parent_id": d.parent_id, "sha256": d.sha256, "created_at": d.created_at,
         "quality_score": (d.quality or {}).get("score")}
    if detail:
        o.update(schema_info=d.schema_info, quality=d.quality, lineage=d.lineage)
    return o


def get_dataset(ctx: Ctx, dataset_id: int) -> Dataset:
    d = ctx.db.query(Dataset).filter_by(id=dataset_id, org_id=ctx.org.id).one_or_none()
    if not d:
        raise NotFound("Dataset not found")
    return d


@router.post("/projects/{project_id}/datasets", status_code=201)
async def upload_dataset(project_id: int, file: UploadFile = File(...), name: str | None = Form(None), ctx: Ctx = Depends(analyst)):
    get_project(ctx.db, ctx.org.id, project_id)
    limit = PLANS.get(ctx.org.plan, PLANS["free"])
    if ctx.db.query(Dataset).filter_by(org_id=ctx.org.id).count() >= limit["datasets"]:
        raise AppError(f"Plan '{ctx.org.plan}' allows {limit['datasets']} datasets", status=429, code="quota_exceeded")
    max_bytes = get_settings().max_upload_mb * 1024 * 1024
    raw = await file.read(max_bytes + 1)          # never read more than the cap + 1 byte
    fname = dataio.safe_filename(file.filename or "upload.csv")
    df = dataio.parse_upload(fname, raw, limit["max_rows"])
    schema, quality = profiling.profile(df)
    ds = Dataset(org_id=ctx.org.id, project_id=project_id, name=name or fname, original_filename=fname, storage_path="pending",
                 n_rows=len(df), n_cols=df.shape[1], sha256=dataio.sha256(raw), schema_info=schema, quality=quality,
                 lineage=[{"op": "upload", "file": fname}], created_by=ctx.user.id)
    ctx.db.add(ds)
    ctx.db.flush()
    ds.storage_path = dataio.save_df(df, ctx.org.id, ds.id)
    record_usage(ctx.db, ctx.org.id, ctx.user.id, "dataset_upload")
    audit(ctx.db, ctx.org.id, ctx.user.id, "dataset.upload", "dataset", ds.id, {"rows": len(df), "file": fname})
    ctx.db.commit()
    return _ds_out(ds, detail=True)


@router.get("/projects/{project_id}/datasets")
def list_datasets(project_id: int, ctx: Ctx = Depends(org_ctx)):
    get_project(ctx.db, ctx.org.id, project_id)
    rows = ctx.db.query(Dataset).filter_by(org_id=ctx.org.id, project_id=project_id).order_by(Dataset.id.desc()).all()
    return [_ds_out(d) for d in rows]


@router.get("/datasets/{dataset_id}")
def get_dataset_(dataset_id: int, ctx: Ctx = Depends(org_ctx)):
    return _ds_out(get_dataset(ctx, dataset_id), detail=True)


@router.get("/datasets/{dataset_id}/preview")
def preview(dataset_id: int, rows: int = 50, ctx: Ctx = Depends(org_ctx)):
    df = dataio.load_df(get_dataset(ctx, dataset_id)).head(min(rows, 500))
    return {"columns": list(df.columns), "rows": json.loads(df.to_json(orient="values", date_format="iso"))}


@router.get("/datasets/{dataset_id}/export")
def export(dataset_id: int, format: str = "csv", ctx: Ctx = Depends(org_ctx)):
    ds = get_dataset(ctx, dataset_id)
    df = dataio.load_df(ds)
    audit(ctx.db, ctx.org.id, ctx.user.id, "dataset.export", "dataset", ds.id, {"format": format})
    ctx.db.commit()
    if format == "xlsx":
        buf = io.BytesIO()
        df.to_excel(buf, index=False, engine="openpyxl")
        return Response(buf.getvalue(), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        headers={"Content-Disposition": f'attachment; filename="dataset_{ds.id}.xlsx"'})
    return Response(df.to_csv(index=False), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="dataset_{ds.id}.csv"'})


@router.delete("/datasets/{dataset_id}", status_code=204)
def delete_dataset(dataset_id: int, ctx: Ctx = Depends(analyst)):
    ds = get_dataset(ctx, dataset_id)
    from pathlib import Path
    Path(ds.storage_path).unlink(missing_ok=True)
    audit(ctx.db, ctx.org.id, ctx.user.id, "dataset.delete", "dataset", ds.id)
    ctx.db.delete(ds)
    ctx.db.commit()


@router.post("/datasets/{dataset_id}/profile")
def reprofile(dataset_id: int, ctx: Ctx = Depends(analyst)):
    ds = get_dataset(ctx, dataset_id)
    ds.schema_info, ds.quality = profiling.profile(dataio.load_df(ds))
    ctx.db.commit()
    return {"schema_info": ds.schema_info, "quality": ds.quality}


# ---------- preprocessing ----------
@router.post("/datasets/{dataset_id}/transform", status_code=201)
def transform(dataset_id: int, body: dict, ctx: Ctx = Depends(analyst)):
    """Apply a pipeline spec {"steps": [...]} and store the result as a NEW dataset version (lineage preserved)."""
    ds = get_dataset(ctx, dataset_id)
    steps = body.get("steps") or []
    if not steps:
        raise AppError("Provide at least one step", code="bad_pipeline")
    df = preprocess.apply_pipeline(dataio.load_df(ds), steps)
    if len(df) == 0:
        raise AppError("The pipeline removed every row", code="empty_result")
    schema, quality = profiling.profile(df)
    new = Dataset(org_id=ctx.org.id, project_id=ds.project_id, name=body.get("name") or f"{ds.name} (v{ds.version + 1})",
                  original_filename=ds.original_filename, storage_path="pending", n_rows=len(df), n_cols=df.shape[1],
                  version=ds.version + 1, parent_id=ds.id, lineage=list(ds.lineage) + [{"op": "pipeline", "steps": steps}],
                  schema_info=schema, quality=quality, sha256="", created_by=ctx.user.id)
    ctx.db.add(new)
    ctx.db.flush()
    new.storage_path = dataio.save_df(df, ctx.org.id, new.id)
    audit(ctx.db, ctx.org.id, ctx.user.id, "dataset.transform", "dataset", new.id, {"parent": ds.id, "steps": len(steps)})
    ctx.db.commit()
    return _ds_out(new, detail=True)


@router.post("/datasets/{dataset_id}/clean")
def auto_clean(dataset_id: int, ctx: Ctx = Depends(analyst)):
    """Suggest a default cleaning pipeline from the quality report (does not apply it)."""
    ds = get_dataset(ctx, dataset_id)
    steps = []
    if ds.quality.get("duplicate_rows"):
        steps.append({"op": "drop_duplicates"})
    num = [c["name"] for c in ds.schema_info["columns"] if c["type"] in ("integer", "float") and c["n_missing"]]
    cat = [c["name"] for c in ds.schema_info["columns"] if c["type"] in ("categorical", "binary") and c["n_missing"]]
    if num:
        steps.append({"op": "impute", "strategy": "median", "columns": num})
    if cat:
        steps.append({"op": "impute", "strategy": "mode", "columns": cat})
    return {"suggested_steps": steps}


@router.post("/projects/{project_id}/pipelines", status_code=201)
def save_pipeline(project_id: int, body: dict, ctx: Ctx = Depends(analyst)):
    get_project(ctx.db, ctx.org.id, project_id)
    a = Analysis(org_id=ctx.org.id, project_id=project_id, kind="pipeline", name=body.get("name", "pipeline"),
                 config={"steps": body.get("steps", [])}, created_by=ctx.user.id)
    ctx.db.add(a)
    ctx.db.commit()
    return {"id": a.id, "name": a.name, "steps": a.config["steps"]}


@router.get("/projects/{project_id}/pipelines")
def list_pipelines(project_id: int, ctx: Ctx = Depends(org_ctx)):
    get_project(ctx.db, ctx.org.id, project_id)
    return [{"id": a.id, "name": a.name, "steps": a.config.get("steps", [])}
            for a in ctx.db.query(Analysis).filter_by(org_id=ctx.org.id, project_id=project_id, kind="pipeline").all()]


@router.post("/datasets/{dataset_id}/apply-pipeline/{pipeline_id}", status_code=201)
def apply_saved(dataset_id: int, pipeline_id: int, ctx: Ctx = Depends(analyst)):
    p = ctx.db.query(Analysis).filter_by(id=pipeline_id, org_id=ctx.org.id, kind="pipeline").one_or_none()
    if not p:
        raise NotFound("Pipeline not found")
    return transform(dataset_id, {"steps": p.config["steps"], "name": None}, ctx)


# ---------- analytics ----------
@router.post("/datasets/{dataset_id}/eda")
def run_eda(dataset_id: int, ctx: Ctx = Depends(analyst)):
    ds = get_dataset(ctx, dataset_id)
    res = eda.run_eda(dataio.load_df(ds), ds.quality)
    a = Analysis(org_id=ctx.org.id, project_id=ds.project_id, dataset_id=ds.id, kind="eda", name=f"EDA: {ds.name}", result=res,
                 created_by=ctx.user.id)
    ctx.db.add(a)
    audit(ctx.db, ctx.org.id, ctx.user.id, "analysis.eda", "dataset", ds.id)
    ctx.db.commit()
    return {"analysis_id": a.id, **res}


@router.get("/projects/{project_id}/analyses")
def list_analyses(project_id: int, kind: str | None = None, ctx: Ctx = Depends(org_ctx)):
    get_project(ctx.db, ctx.org.id, project_id)
    q = ctx.db.query(Analysis).filter_by(org_id=ctx.org.id, project_id=project_id).filter(Analysis.kind != "pipeline")
    if kind:
        q = q.filter_by(kind=kind)
    return [{"id": a.id, "kind": a.kind, "name": a.name, "dataset_id": a.dataset_id, "status": a.status, "created_at": a.created_at}
            for a in q.order_by(Analysis.id.desc()).limit(100).all()]


@router.get("/analyses/{analysis_id}")
def get_analysis(analysis_id: int, ctx: Ctx = Depends(org_ctx)):
    a = ctx.db.query(Analysis).filter_by(id=analysis_id, org_id=ctx.org.id).one_or_none()
    if not a:
        raise NotFound("Analysis not found")
    return {"id": a.id, "kind": a.kind, "name": a.name, "dataset_id": a.dataset_id, "config": a.config, "result": a.result,
            "created_at": a.created_at}


@router.get("/analyses/{analysis_id}/export")
def export_analysis(analysis_id: int, format: str = "json", ctx: Ctx = Depends(org_ctx)):
    a = ctx.db.query(Analysis).filter_by(id=analysis_id, org_id=ctx.org.id).one_or_none()
    if not a:
        raise NotFound("Analysis not found")
    res = {k: v for k, v in a.result.items() if k != "charts"}
    if format == "csv":
        rows = a.result.get("descriptive", {})
        df = pd.DataFrame(rows).T.reset_index().rename(columns={"index": "column"})
        return Response(df.to_csv(index=False), media_type="text/csv")
    return Response(json.dumps(res, default=str), media_type="application/json")
