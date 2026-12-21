"""Project summary reports (built from stored analyses, experiments and interventions), HTML export and scheduling."""
from __future__ import annotations

import html
import logging
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from ..models import Analysis, Dataset, Experiment, Intervention, MLModel, Organization, Report, ReportSchedule
from .common import notify, send_email

log = logging.getLogger("causalmind.reports")


def build_content(db: Session, org_id: int, project_id: int) -> dict:
    q = lambda M: db.query(M).filter_by(org_id=org_id, project_id=project_id)
    causal = []
    for a in q(Analysis).filter_by(kind="causal").order_by(Analysis.id.desc()).limit(10):
        r = a.result or {}
        prim = next((m for m in r.get("methods", []) if m["method"] == r.get("primary_method")), None)
        causal.append({"analysis_id": a.id, "treatment": r.get("treatment"), "outcome": r.get("outcome"), "primary_method": r.get("primary_method"),
                       "att": prim and prim.get("att"), "naive": next((m["att"] for m in r.get("methods", []) if m["method"] == "naive"), None),
                       "verdict": r.get("verdict"), "methods_agree": (r.get("comparison") or {}).get("agree")})
    exps = []
    for e in q(Experiment).order_by(Experiment.id.desc()).limit(10):
        c = (e.result or {}).get("comparisons") or []
        exps.append({"id": e.id, "name": e.name, "status": e.status, "comparison": c[0] if c else None, "predicted_vs_observed": e.predicted_vs_observed or None})
    ivs = [{"id": i.id, "name": i.name, "status": i.status, "predicted_effect": i.predicted_effect, "predicted_sd": i.predicted_sd}
           for i in q(Intervention).order_by(Intervention.id.desc()).limit(20)]
    models = [{"id": m.id, "name": m.name, "version": m.version, "metrics": m.metrics, "active": m.is_active} for m in q(MLModel).order_by(MLModel.id.desc()).limit(10)] \
        if hasattr(MLModel, "project_id") else []
    n_ds = q(Dataset).count()
    findings = []
    for c in causal:
        if c["att"] and c["naive"]:
            findings.append(f"{c['treatment']} → {c['outcome']}: causal estimate {c['att']['point']:.4g} vs naive {c['naive']['point']:.4g} "
                            f"({c['primary_method']}).")
    for e in exps:
        p = e["predicted_vs_observed"]
        if p:
            findings.append(f"Experiment '{e['name']}': {p['message']}")
    return {"generated_at": datetime.now(timezone.utc).isoformat(), "datasets": n_ds, "causal_analyses": causal, "experiments": exps,
            "interventions": ivs, "models": models, "findings": findings}


def to_html(title: str, c: dict) -> str:
    e = html.escape
    rows = "".join(f"<li>{e(f)}</li>" for f in c["findings"]) or "<li>No findings yet.</li>"
    ivr = "".join(f"<tr><td>{e(i['name'])}</td><td>{e(i['status'])}</td><td>{'' if i['predicted_effect'] is None else round(i['predicted_effect'], 4)}</td></tr>" for i in c["interventions"])
    return (f"<!doctype html><meta charset=utf-8><title>{e(title)}</title><style>body{{font:15px system-ui;max-width:780px;margin:2rem auto;padding:0 1rem}}"
            f"td,th{{border-bottom:1px solid #ddd;padding:4px 8px;text-align:left}}</style><h1>{e(title)}</h1><p>Generated {e(c['generated_at'])}. "
            f"{c['datasets']} dataset(s), {len(c['causal_analyses'])} causal analyses, {len(c['experiments'])} experiments.</p><h2>Findings</h2><ul>{rows}</ul>"
            f"<h2>Interventions</h2><table><tr><th>Name</th><th>Status</th><th>Predicted effect</th></tr>{ivr}</table>"
            "<p><small>Estimates are conditional on the assumptions recorded with each analysis.</small></p>")


def to_csv(c: dict) -> str:
    import csv, io
    b = io.StringIO()
    w = csv.writer(b)
    w.writerow(["type", "name", "status_or_method", "estimate", "ci_lo", "ci_hi"])
    for a in c["causal_analyses"]:
        att = a["att"] or {}
        w.writerow(["causal", f"{a['treatment']}->{a['outcome']}", a["primary_method"], att.get("point"), att.get("lo"), att.get("hi")])
    for x in c["experiments"]:
        cmp_ = x["comparison"] or {}
        w.writerow(["experiment", x["name"], x["status"], cmp_.get("difference"), cmp_.get("ci_lo"), cmp_.get("ci_hi")])
    return b.getvalue()


def run_due_schedules(db: Session) -> int:
    """Generate reports for schedules whose interval has elapsed. Returns the number generated. Idempotent per interval."""
    now = datetime.now(timezone.utc)
    done = 0
    for s in db.query(ReportSchedule).filter_by(active=True).all():
        last = s.last_run_at
        if last is not None and last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        if last is not None and now - last < timedelta(hours=s.every_hours):
            continue
        try:
            content = build_content(db, s.org_id, s.project_id)
            db.add(Report(org_id=s.org_id, project_id=s.project_id, title=f"{s.title} ({now:%Y-%m-%d %H:%M})", kind="scheduled", content=content))
            for r in s.recipients or []:
                send_email(db, r, s.title, "\n".join(content["findings"]) or "No new findings.")
            s.last_run_at = now
            db.commit()
            done += 1
        except Exception:                      # one bad schedule must not block the others
            db.rollback()
            log.exception("schedule %s failed", s.id)
    return done
