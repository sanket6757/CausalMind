from datetime import timedelta

from fastapi import APIRouter, Depends

from ...core.errors import AppError, NotFound
from ...models import PLANS, Analysis, Dataset, Job, MLModel
from ...services import dataio, ml
from ...services.common import audit, check_quota, get_project, record_usage
from ...services.jobs import enqueue
from ...services.model_ops import model_out, train_model
from ..deps import Ctx, analyst, org_ctx
from .datasets import get_dataset

router = APIRouter(prefix="/orgs/{org_id}", tags=["ml"])


def _job_out(j: Job):
    return {"id": j.id, "kind": j.kind, "status": j.status, "attempts": j.attempts, "result": j.result, "error": j.error,
            "created_at": j.created_at, "started_at": j.started_at, "finished_at": j.finished_at}


@router.post("/datasets/{dataset_id}/ml/detect")
def detect(dataset_id: int, body: dict, ctx: Ctx = Depends(org_ctx)):
    df = dataio.load_df(get_dataset(ctx, dataset_id))
    prob = ml.detect_problem(df, body.get("target"))
    feats, info = ml.select_features(df, body["target"], prob["task"], None) if body.get("target") and prob["task"] != "clustering" else ([], {})
    return {**prob, "suggested_features": feats, "feature_selection": info}


@router.post("/datasets/{dataset_id}/models", status_code=201)
def train(dataset_id: int, body: dict, run_async: bool = False, ctx: Ctx = Depends(analyst)):
    get_dataset(ctx, dataset_id)
    check_quota(ctx.db, ctx.org, "model_train", "models_per_month", timedelta(days=30))
    if not body.get("target"):
        raise AppError("'target' is required for supervised training", code="missing_target")
    payload = {**body, "dataset_id": dataset_id, "user_id": ctx.user.id}
    if run_async:
        job = enqueue(ctx.db, ctx.org.id, "train_model", payload)
        return {"job": _job_out(job)}
    return model_out(train_model(ctx.db, ctx.org.id, ctx.user.id, payload), detail=True)


@router.get("/jobs/{job_id}")
def job_status(job_id: int, ctx: Ctx = Depends(org_ctx)):
    j = ctx.db.query(Job).filter_by(id=job_id, org_id=ctx.org.id).one_or_none()
    if not j:
        raise NotFound("Job not found")
    return _job_out(j)


@router.get("/jobs")
def list_jobs(ctx: Ctx = Depends(org_ctx)):
    return [_job_out(j) for j in ctx.db.query(Job).filter_by(org_id=ctx.org.id).order_by(Job.id.desc()).limit(50).all()]


@router.get("/projects/{project_id}/models")
def list_models(project_id: int, active_only: bool = False, ctx: Ctx = Depends(org_ctx)):
    get_project(ctx.db, ctx.org.id, project_id)
    q = ctx.db.query(MLModel).filter_by(org_id=ctx.org.id, project_id=project_id)
    if active_only:
        q = q.filter_by(is_active=True)
    return [model_out(m) for m in q.order_by(MLModel.id.desc()).all()]


def _model(ctx, model_id) -> MLModel:
    m = ctx.db.query(MLModel).filter_by(id=model_id, org_id=ctx.org.id).one_or_none()
    if not m:
        raise NotFound("Model not found")
    return m


@router.get("/models/{model_id}")
def get_model(model_id: int, ctx: Ctx = Depends(org_ctx)):
    return model_out(_model(ctx, model_id), detail=True)


@router.post("/models/{model_id}/activate")
def activate(model_id: int, ctx: Ctx = Depends(analyst)):
    m = _model(ctx, model_id)
    ctx.db.query(MLModel).filter_by(org_id=ctx.org.id, project_id=m.project_id, name=m.name).update({"is_active": False})
    m.is_active = True
    audit(ctx.db, ctx.org.id, ctx.user.id, "model.activate", "model", m.id)
    ctx.db.commit()
    return model_out(m)


@router.post("/models/{model_id}/predict")
def predict(model_id: int, body: dict, ctx: Ctx = Depends(org_ctx)):
    rows = body.get("rows")
    if not isinstance(rows, list) or not rows or len(rows) > 5000:
        raise AppError("'rows' must be a non-empty list (max 5000)", code="bad_rows")
    record_usage(ctx.db, ctx.org.id, ctx.user.id, "prediction", len(rows))
    ctx.db.commit()
    return ml.predict(_model(ctx, model_id), rows)


@router.delete("/models/{model_id}", status_code=204)
def delete_model(model_id: int, ctx: Ctx = Depends(analyst)):
    from pathlib import Path
    m = _model(ctx, model_id)
    Path(m.artifact_path).unlink(missing_ok=True)
    ctx.db.delete(m)
    audit(ctx.db, ctx.org.id, ctx.user.id, "model.delete", "model", model_id)
    ctx.db.commit()


# ---- unsupervised + forecasting (stored as analyses) ----
def _store(ctx, ds, kind, name, config, result):
    a = Analysis(org_id=ctx.org.id, project_id=ds.project_id, dataset_id=ds.id, kind=kind, name=name, config=config, result=result,
                 created_by=ctx.user.id)
    ctx.db.add(a)
    ctx.db.commit()
    return {"analysis_id": a.id, **result}


@router.post("/datasets/{dataset_id}/ml/cluster")
def cluster(dataset_id: int, body: dict, ctx: Ctx = Depends(analyst)):
    ds = get_dataset(ctx, dataset_id)
    return _store(ctx, ds, "cluster", f"Clusters: {ds.name}", body, ml.cluster(dataio.load_df(ds), body.get("features"), body.get("k")))


@router.post("/datasets/{dataset_id}/ml/anomalies")
def anomalies(dataset_id: int, body: dict, ctx: Ctx = Depends(analyst)):
    ds = get_dataset(ctx, dataset_id)
    return _store(ctx, ds, "anomaly", f"Anomalies: {ds.name}", body,
                  ml.anomalies(dataio.load_df(ds), body.get("features"), float(body.get("contamination", 0.02))))


@router.post("/datasets/{dataset_id}/ml/forecast")
def forecast(dataset_id: int, body: dict, ctx: Ctx = Depends(analyst)):
    ds = get_dataset(ctx, dataset_id)
    if not body.get("time_column") or not body.get("value_column"):
        raise AppError("'time_column' and 'value_column' are required", code="missing_fields")
    res = ml.forecast(dataio.load_df(ds), body["time_column"], body["value_column"], int(body.get("horizon", 12)), body.get("frequency"),
                      body.get("aggregation", "sum"))
    return _store(ctx, ds, "forecast", f"Forecast {body['value_column']}", body, res)
