import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends

from ...core.errors import AppError, NotFound
from ...models import Analysis, Experiment, Intervention, MLModel
from ...services import dataio, experiments as ex, ml
from ...services.common import audit, get_project, notify
from ..deps import Ctx, analyst, org_ctx
from .datasets import get_dataset

router = APIRouter(prefix="/orgs/{org_id}", tags=["experiments"])


def iv_out(i: Intervention):
    out = {"id": i.id, "project_id": i.project_id, "name": i.name, "treatment": i.treatment, "description": i.description,
           "cost_per_unit": i.cost_per_unit, "efficacy": i.efficacy, "value_per_outcome": i.value_per_outcome,
           "predicted_effect": i.predicted_effect, "predicted_sd": i.predicted_sd, "status": i.status, "created_at": i.created_at}
    try:
        out["economics"] = ex.economics(i)
    except AppError:
        out["economics"] = None
    return out


def _iv(ctx, iid) -> Intervention:
    i = ctx.db.query(Intervention).filter_by(id=iid, org_id=ctx.org.id).one_or_none()
    if not i:
        raise NotFound("Intervention not found")
    return i


def _exp(ctx, eid) -> Experiment:
    e = ctx.db.query(Experiment).filter_by(id=eid, org_id=ctx.org.id).one_or_none()
    if not e:
        raise NotFound("Experiment not found")
    return e


def exp_out(e: Experiment):
    return {"id": e.id, "project_id": e.project_id, "intervention_id": e.intervention_id, "name": e.name, "hypothesis": e.hypothesis,
            "metric": e.metric, "metric_type": e.metric_type, "groups": e.groups, "design": e.design, "status": e.status,
            "result": e.result, "predicted_vs_observed": e.predicted_vs_observed, "created_at": e.created_at}


# ---------------- interventions ----------------
@router.post("/projects/{project_id}/interventions", status_code=201)
def create_intervention(project_id: int, body: dict, ctx: Ctx = Depends(analyst)):
    get_project(ctx.db, ctx.org.id, project_id)
    if not body.get("name") or not body.get("treatment"):
        raise AppError("'name' and 'treatment' are required", code="missing_fields")
    pe, psd = body.get("predicted_effect"), body.get("predicted_sd")
    if body.get("from_analysis_id"):             # take the belief straight from a causal analysis
        a = ctx.db.query(Analysis).filter_by(id=body["from_analysis_id"], org_id=ctx.org.id, kind="causal").one_or_none()
        if not a:
            raise NotFound("Causal analysis not found")
        prim = next(m for m in a.result["methods"] if m["method"] == a.result["primary_method"])
        pe, psd = prim["att"]["point"], prim["att"]["se"]
        extra = float(body.get("bias_allowance", 0.5))
        if psd is not None:                       # widen for unmeasured confounding (observational estimates are priors, not answers)
            psd = float(np.hypot(psd, max(extra * abs(pe), 0.01)))
    i = Intervention(org_id=ctx.org.id, project_id=project_id, name=body["name"], treatment=body["treatment"],
                     description=body.get("description", ""), cost_per_unit=float(body.get("cost_per_unit", 0)),
                     efficacy=float(body.get("efficacy", 1.0)), value_per_outcome=float(body.get("value_per_outcome", 0)),
                     predicted_effect=pe, predicted_sd=psd)
    ctx.db.add(i)
    audit(ctx.db, ctx.org.id, ctx.user.id, "intervention.create", "intervention", None, {"name": i.name})
    ctx.db.commit()
    return iv_out(i)


@router.get("/projects/{project_id}/interventions")
def list_interventions(project_id: int, ctx: Ctx = Depends(org_ctx)):
    get_project(ctx.db, ctx.org.id, project_id)
    return [iv_out(i) for i in ctx.db.query(Intervention).filter_by(org_id=ctx.org.id, project_id=project_id).order_by(Intervention.id.desc()).all()]


@router.get("/interventions/{iid}")
def get_intervention(iid: int, ctx: Ctx = Depends(org_ctx)):
    return iv_out(_iv(ctx, iid))


@router.patch("/interventions/{iid}")
def update_intervention(iid: int, body: dict, ctx: Ctx = Depends(analyst)):
    i = _iv(ctx, iid)
    for k in ("name", "description", "cost_per_unit", "efficacy", "value_per_outcome", "predicted_effect", "predicted_sd", "status"):
        if k in body:
            setattr(i, k, body[k])
    if i.status not in ("proposed", "piloting", "rolled_out", "rejected"):
        raise AppError("Invalid status", code="bad_status")
    ctx.db.commit()
    return iv_out(i)


@router.post("/projects/{project_id}/interventions/plan")
def plan(project_id: int, body: dict | None = None, ctx: Ctx = Depends(org_ctx)):
    """Rank interventions by value of information (what is worth piloting first)."""
    get_project(ctx.db, ctx.org.id, project_id)
    body = body or {}
    rows = []
    for i in ctx.db.query(Intervention).filter_by(org_id=ctx.org.id, project_id=project_id).all():
        if i.predicted_effect is None or not i.predicted_sd:
            continue
        e = ex.economics(i)
        units = float(body.get("units_per_year", {}).get(str(i.id), body.get("default_units_per_year", 10000)))
        rows.append({"id": i.id, "name": i.name, **e, "units_per_year": units, "evpi_annual": e["evpi_per_unit"] * units,
                     "annual_value_if_act_now": max(e["net_per_unit_at_estimate"], 0) * units,
                     "recommendation": ("act without pilot" if e["p_worthwhile"] > 0.9 else "deprioritise" if e["p_worthwhile"] < 0.15 else "pilot")})
    rows.sort(key=lambda r: -r["evpi_annual"])
    return {"ranked": rows, "note": "EVPI = what the uncertainty could cost per year; pilot where it is large relative to pilot cost."}


# ---------------- experiments ----------------
@router.post("/experiments/sample-size")
def sample_size(body: dict, ctx: Ctx = Depends(org_ctx)):
    kind = body.get("metric_type", "binary")
    common = dict(alpha=float(body.get("alpha", 0.05)), power=float(body.get("power", 0.8)), arms=int(body.get("arms", 2)))
    if kind == "binary":
        return ex.sample_size_binary(float(body["baseline"]), float(body["mde"]), relative=bool(body.get("relative", False)),
                                     ratio=float(body.get("ratio", 1.0)), **common)
    return ex.sample_size_continuous(float(body["sd"]), float(body["mde"]), ratio=float(body.get("ratio", 1.0)), **common)


@router.post("/projects/{project_id}/experiments", status_code=201)
def create_experiment(project_id: int, body: dict, ctx: Ctx = Depends(analyst)):
    get_project(ctx.db, ctx.org.id, project_id)
    if not body.get("name"):
        raise AppError("'name' is required", code="missing_fields")
    groups = ex.validate_groups(body.get("groups") or [{"name": "control", "weight": 1, "is_control": True}, {"name": "treatment", "weight": 1}])
    if body.get("intervention_id"):
        _iv(ctx, body["intervention_id"])
    design = body.get("design") or {}
    if body.get("baseline") and body.get("mde"):
        d = (ex.sample_size_binary if body.get("metric_type", "binary") == "binary" else None)
        if d:
            design = {**design, **d(float(body["baseline"]), float(body["mde"]), arms=len(groups), relative=bool(body.get("relative", False)))}
    e = Experiment(org_id=ctx.org.id, project_id=project_id, intervention_id=body.get("intervention_id"), name=body["name"],
                   hypothesis=body.get("hypothesis", ""), metric=body.get("metric", "conversion"), metric_type=body.get("metric_type", "binary"),
                   groups=groups, design=design, created_by=ctx.user.id)
    if e.metric_type not in ("binary", "continuous"):
        raise AppError("metric_type must be binary or continuous", code="bad_input")
    ctx.db.add(e)
    audit(ctx.db, ctx.org.id, ctx.user.id, "experiment.create", "experiment", None, {"name": e.name})
    ctx.db.commit()
    return exp_out(e)


@router.get("/projects/{project_id}/experiments")
def list_experiments(project_id: int, ctx: Ctx = Depends(org_ctx)):
    get_project(ctx.db, ctx.org.id, project_id)
    return [exp_out(e) for e in ctx.db.query(Experiment).filter_by(org_id=ctx.org.id, project_id=project_id).order_by(Experiment.id.desc()).all()]


@router.get("/experiments/{eid}")
def get_experiment(eid: int, ctx: Ctx = Depends(org_ctx)):
    return exp_out(_exp(ctx, eid))


@router.post("/experiments/{eid}/start")
def start(eid: int, ctx: Ctx = Depends(analyst)):
    e = _exp(ctx, eid)
    if e.status != "draft":
        raise AppError(f"Cannot start an experiment in status '{e.status}'", code="bad_state")
    e.status = "running"
    audit(ctx.db, ctx.org.id, ctx.user.id, "experiment.start", "experiment", e.id)
    ctx.db.commit()
    return exp_out(e)


@router.post("/experiments/{eid}/assign")
def assign(eid: int, body: dict, ctx: Ctx = Depends(org_ctx)):
    e = _exp(ctx, eid)
    ids = body.get("unit_ids")
    if not isinstance(ids, list) or not ids or len(ids) > 20000:
        raise AppError("'unit_ids' must be a list of 1..20000 ids", code="bad_input")
    return {"assignments": {str(u): ex.assign(str(u), e.id, e.groups) for u in ids}}


@router.post("/experiments/{eid}/observations")
def add_observations(eid: int, body: dict, ctx: Ctx = Depends(analyst)):
    """Add aggregated rows ({group, n, successes | sum, sum_sq}) or raw rows ({group, outcome})."""
    e = _exp(ctx, eid)
    if e.status not in ("running", "draft"):
        raise AppError(f"Experiment is {e.status}", code="bad_state")
    names = {g["name"] for g in e.groups}
    new = []
    for r in body.get("rows", []):
        if r.get("group") not in names:
            raise AppError(f"Unknown group '{r.get('group')}'", code="bad_group")
        if "outcome" in r:
            v = float(r["outcome"])
            if e.metric_type == "binary" and v not in (0.0, 1.0):
                raise AppError("Binary outcomes must be 0 or 1", code="bad_input")
            new.append({"group": r["group"], "n": 1, "successes": int(v) if e.metric_type == "binary" else 0, "sum": v, "sum_sq": v * v})
        else:
            if int(r.get("n", 0)) <= 0:
                raise AppError("'n' must be positive", code="bad_input")
            if e.metric_type == "binary" and not 0 <= int(r.get("successes", 0)) <= int(r["n"]):
                raise AppError("0 <= successes <= n is required", code="bad_input")
            new.append({k: r.get(k, 0) for k in ("n", "successes", "sum", "sum_sq")} | {"group": r["group"]})
    if not new:
        raise AppError("No observations provided", code="bad_input")
    e.observations = list(e.observations) + new
    if e.status == "draft":
        e.status = "running"
    ctx.db.commit()
    return {"n_rows_added": len(new), "total_n": sum(o["n"] for o in e.observations)}


@router.post("/experiments/{eid}/analyze")
def analyze(eid: int, body: dict | None = None, ctx: Ctx = Depends(analyst)):
    body = body or {}
    e = _exp(ctx, eid)
    if not e.observations:
        raise AppError("No observations recorded yet", code="insufficient_data")
    res = ex.analyse(e.metric_type, e.groups, e.observations, float(body.get("alpha", 0.05)), e.design.get("n_per_control"))
    e.result = res
    # compare with what the causal model predicted, and update the belief (Phase 9: predicted vs observed)
    if e.intervention_id and res["comparisons"] and e.metric_type == "binary":
        i = _iv(ctx, e.intervention_id)
        if i.predicted_effect is not None and i.predicted_sd and i.value_per_outcome:
            c = res["comparisons"][0]
            # experiment compares treatment vs control on the OUTCOME; a remediation lowers the outcome, so effect of the EXPOSURE = -difference
            obs_effect = -c["difference"] if body.get("remediation", True) else c["difference"]
            be = ex.economics(i)["breakeven_effect"]
            upd = ex.update_belief(i.predicted_effect, i.predicted_sd, obs_effect, c["se"], be, float(body.get("go_threshold", 0.5)))
            e.predicted_vs_observed = upd
            if not upd["prediction_held"]:
                notify(ctx.db, e.created_by or ctx.user.id, ctx.org.id, f"Experiment '{e.name}' contradicts the prediction", upd["message"])
    if body.get("conclude"):
        e.status = "analysed"
    audit(ctx.db, ctx.org.id, ctx.user.id, "experiment.analyze", "experiment", e.id)
    ctx.db.commit()
    return exp_out(e)


# ---------------- what-if ----------------
@router.post("/analyses/{analysis_id}/whatif")
def whatif_causal(analysis_id: int, body: dict, ctx: Ctx = Depends(org_ctx)):
    a = ctx.db.query(Analysis).filter_by(id=analysis_id, org_id=ctx.org.id, kind="causal").one_or_none()
    if not a:
        raise NotFound("Causal analysis not found")
    prim = next(m for m in a.result["methods"] if m["method"] == a.result["primary_method"])
    scenarios = body.get("scenarios") or [body]
    out = []
    for s in scenarios:
        eff = prim["att"]
        se = eff["se"] if eff["se"] is not None else abs(eff["point"]) * 0.3
        extra = float(s.get("bias_allowance", 0.0))
        se = float(np.hypot(se, extra * abs(eff["point"])))
        r = ex.whatif(eff["point"], se, int(s["population"]), float(s.get("exposed_share", a.result["n_treated"] / a.result["n"])),
                      float(s.get("efficacy", 1.0)), float(s.get("cost_per_unit", 0)), float(s.get("value_per_outcome", 0)),
                      s.get("baseline_rate"), higher_is_worse=bool(s.get("higher_is_worse", True)))
        out.append({"name": s.get("name", "scenario"), "assumptions": s, **r})
    out.sort(key=lambda r: -r["net_value"]["mean"])
    return {"basis": {"method": prim["method"], "att": eff, "treatment": a.result["treatment"], "outcome": a.result["outcome"]},
            "scenarios": out, "caveat": "Scenario results inherit every assumption of the causal analysis (see its assumptions register)."}


@router.post("/models/{model_id}/whatif")
def whatif_model(model_id: int, body: dict, ctx: Ctx = Depends(org_ctx)):
    """PREDICTIVE what-if: change a feature, see the model's prediction move. This is NOT a causal effect."""
    m = ctx.db.query(MLModel).filter_by(id=model_id, org_id=ctx.org.id).one_or_none()
    if not m:
        raise NotFound("Model not found")
    ds = get_dataset(ctx, m.dataset_id)
    df = dataio.load_df(ds)[m.features].head(int(min(body.get("sample", 500), 5000)))
    changes = body.get("changes") or {}
    mod = df.copy()
    for c, v in changes.items():
        if c not in mod.columns:
            raise AppError(f"Unknown feature '{c}'", code="unknown_column")
        mod[c] = v
    a = ml.predict(m, df.to_dict("records"))["predictions"]
    b = ml.predict(m, mod.to_dict("records"))["predictions"]
    def score(p):
        return float(p["probabilities"].get("1", p["probabilities"].get(1, 0))) if "probabilities" in p else float(p["prediction"])
    sa, sb = np.array([score(x) for x in a]), np.array([score(x) for x in b])
    return {"mean_before": float(sa.mean()), "mean_after": float(sb.mean()), "mean_change": float((sb - sa).mean()), "n": len(sa),
            "warning": "Predictive association only. A model can be right about who churns and wrong about what would change it; use a causal analysis or an experiment before acting."}
