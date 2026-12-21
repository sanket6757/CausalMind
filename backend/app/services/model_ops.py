"""Shared training logic used by the synchronous route and the background job."""
from datetime import timedelta

from sqlalchemy import func
from sqlalchemy.orm import Session

from ..core.errors import NotFound
from ..models import Analysis, Dataset, MLModel, Organization
from . import dataio, ml
from .common import audit, check_quota, notify, record_usage
from .jobs import handler


def train_model(db: Session, org_id: int, user_id: int, p: dict) -> MLModel:
    ds = db.query(Dataset).filter_by(id=p["dataset_id"], org_id=org_id).one_or_none()
    if not ds:
        raise NotFound("Dataset not found")
    df = dataio.load_df(ds)
    res = ml.train_supervised(df, p["target"], p.get("features"), p.get("algorithms"), tune=bool(p.get("tune")),
                              cv_folds=int(p.get("cv_folds", 5)), seed=int(p.get("seed", 0)), task=p.get("task"))
    name = p.get("name") or f"{res['target']} {res['task']}"
    version = (db.query(func.max(MLModel.version)).filter_by(org_id=org_id, project_id=ds.project_id, name=name).scalar() or 0) + 1
    db.query(MLModel).filter_by(org_id=org_id, project_id=ds.project_id, name=name).update({"is_active": False})
    best = res["comparison"][0]
    m = MLModel(org_id=org_id, project_id=ds.project_id, dataset_id=ds.id, name=name, version=version, task=res["task"],
                algorithm=res["best_algorithm"], target=res["target"], features=res["features"], metrics=best["test"],
                comparison=res["comparison"], explanation={**res["explanation"], "baseline": res["baseline"],
                                                          "feature_selection": res["feature_selection"], "problem": res["problem"]},
                created_by=user_id, is_active=True)
    db.add(m)
    db.flush()
    meta = {"features": res["features"], "task": res["task"], "classes": res["classes"], "target": res["target"], "dataset_id": ds.id,
            "dataset_sha": ds.sha256, "dataset_version": ds.version, "algorithm": res["best_algorithm"]}
    m.artifact_path = ml.save_model(org_id, m.id, res["pipeline"], meta)
    record_usage(db, org_id, user_id, "model_train")
    audit(db, org_id, user_id, "model.train", "model", m.id, {"algorithm": m.algorithm, "version": version})
    db.commit()
    return m


def model_out(m: MLModel, detail=False):
    o = {"id": m.id, "project_id": m.project_id, "dataset_id": m.dataset_id, "name": m.name, "version": m.version, "task": m.task,
         "algorithm": m.algorithm, "target": m.target, "metrics": m.metrics, "is_active": m.is_active, "created_at": m.created_at}
    if detail:
        o.update(features=m.features, comparison=m.comparison, explanation=m.explanation)
    return o


@handler("train_model")
def _job_train(db, job, payload):
    m = train_model(db, job.org_id, payload["user_id"], payload)
    notify(db, payload["user_id"], job.org_id, f"Model '{m.name}' v{m.version} finished training",
           f"Best: {m.algorithm}. Metrics: {m.metrics}")
    db.commit()
    return {"model_id": m.id}
