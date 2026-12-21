from fastapi import APIRouter, Depends
import pandas as pd

from ...core.errors import AppError, NotFound
from ...models import Analysis
from ...services import causal_engine as ce, causal_methods as cm, dataio
from ...services.common import audit
from ..deps import Ctx, analyst, org_ctx
from .datasets import get_dataset

router = APIRouter(prefix="/orgs/{org_id}", tags=["causal"])


def _analysis(ctx, aid, kind="causal") -> Analysis:
    a = ctx.db.query(Analysis).filter_by(id=aid, org_id=ctx.org.id, kind=kind).one_or_none()
    if not a:
        raise NotFound("Causal analysis not found")
    return a


@router.post("/datasets/{dataset_id}/causal/suggest")
def suggest(dataset_id: int, body: dict, ctx: Ctx = Depends(org_ctx)):
    df = dataio.load_df(get_dataset(ctx, dataset_id))
    return ce.suggest_variables(df, body.get("treatment"), body.get("outcome"))


@router.post("/datasets/{dataset_id}/causal/graph")
def graph(dataset_id: int, body: dict, ctx: Ctx = Depends(org_ctx)):
    df = dataio.load_df(get_dataset(ctx, dataset_id))
    if not body.get("treatment") or not body.get("outcome"):
        raise AppError("'treatment' and 'outcome' are required", code="missing_fields")
    return ce.build_graph(body["treatment"], body["outcome"], body.get("covariates", []), body.get("edges"), list(df.columns), body.get("latent"))


@router.post("/datasets/{dataset_id}/causal/analyze", status_code=201)
def analyze(dataset_id: int, body: dict, ctx: Ctx = Depends(analyst)):
    ds = get_dataset(ctx, dataset_id)
    res = ce.analyze(dataio.load_df(ds), body)
    a = Analysis(org_id=ctx.org.id, project_id=ds.project_id, dataset_id=ds.id, kind="causal",
                 name=f"Causal: {body['treatment']} → {body['outcome']}", config=body, result=res, created_by=ctx.user.id)
    ctx.db.add(a)
    audit(ctx.db, ctx.org.id, ctx.user.id, "analysis.causal", "dataset", ds.id, {"treatment": body["treatment"], "outcome": body["outcome"]})
    ctx.db.commit()
    return {"analysis_id": a.id, **res}


@router.post("/datasets/{dataset_id}/causal/hypotheses", status_code=201)
def hypotheses(dataset_id: int, body: dict, ctx: Ctx = Depends(analyst)):
    ds = get_dataset(ctx, dataset_id)
    if not body.get("outcome") or not body.get("candidates"):
        raise AppError("'outcome' and 'candidates' are required", code="missing_fields")
    res = ce.rank_hypotheses(dataio.load_df(ds), body["outcome"], body["candidates"], body.get("covariates", []), body.get("min_effect"),
                             int(min(body.get("n_boot", 60), 200)), adjust_for_other_candidates=bool(body.get("adjust_for_other_candidates")))
    a = Analysis(org_id=ctx.org.id, project_id=ds.project_id, dataset_id=ds.id, kind="causal_hypotheses",
                 name=f"Hypotheses for {body['outcome']}", config=body, result=res, created_by=ctx.user.id)
    ctx.db.add(a)
    ctx.db.commit()
    return {"analysis_id": a.id, **res}


@router.post("/analyses/{analysis_id}/counterfactual")
def counterfactual(analysis_id: int, body: dict, ctx: Ctx = Depends(org_ctx)):
    a = _analysis(ctx, analysis_id)
    cfg = a.config
    df = dataio.load_df(get_dataset(ctx, a.dataset_id))
    covs = a.result["covariates"]
    D = cm.prepare(df, cfg["treatment"], cfg["outcome"], covs)
    rows = body.get("rows")
    if not rows:                                   # default: aggregate counterfactual only, on a few real rows
        rows = df[covs].head(1).to_dict("records") if covs else [{}]
    R = pd.DataFrame(rows)
    miss = [c for c in covs if c not in R.columns]
    if miss:
        raise AppError(f"Rows are missing covariates: {miss}", code="missing_features")
    return cm.counterfactual(D, R, covs, n_boot=int(min(body.get("n_boot", 40), 100)), flexible=bool(cfg.get("flexible", False)))


@router.patch("/analyses/{analysis_id}/assumptions/{assumption_id}")
def update_assumption(analysis_id: int, assumption_id: str, body: dict, ctx: Ctx = Depends(analyst)):
    """Analysts record their own judgement on untestable assumptions (assumed / justified / violated) with a note."""
    a = _analysis(ctx, analysis_id)
    res = dict(a.result)
    ass = [dict(x) for x in res["assumptions"]]
    target = next((x for x in ass if x["id"] == assumption_id), None)
    if not target:
        raise NotFound("Assumption not found")
    if body.get("status") not in ("assumed", "justified", "violated"):
        raise AppError("status must be one of: assumed, justified, violated", code="bad_status")
    if target["testable"]:
        raise AppError("Testable assumptions are evaluated automatically", code="not_editable")
    target["status"], target["note"] = body["status"], str(body.get("note", ""))[:1000]
    res["assumptions"] = ass
    a.result = res
    audit(ctx.db, ctx.org.id, ctx.user.id, "assumption.update", "analysis", a.id, {"assumption": assumption_id, "status": body["status"]})
    ctx.db.commit()
    return target
