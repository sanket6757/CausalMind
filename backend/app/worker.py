"""Optional Celery worker:  celery -A app.worker.celery_app worker -l info   (needs CM_REDIS_URL)."""
from celery import Celery

from .core.config import get_settings

_s = get_settings()
celery_app = Celery("causalmind", broker=_s.redis_url or "memory://", backend=_s.redis_url or "cache+memory://")
celery_app.conf.task_acks_late = True
celery_app.conf.beat_schedule = {"run-due-report-schedules": {"task": "causalmind.run_due_schedules", "schedule": 300.0}}


@celery_app.task(name="causalmind.run_job")
def run_job_task(job_id: int):
    from .services.jobs import run_job
    run_job(job_id)


@celery_app.task(name="causalmind.run_due_schedules")
def run_due_schedules_task():
    from .db.session import SessionLocal
    from .services.reports import run_due_schedules
    with SessionLocal() as db:
        return run_due_schedules(db)
