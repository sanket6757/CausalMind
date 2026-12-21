"""Background jobs with status tracking and automatic retries.

Default backend: a thread pool in the API process (no extra infrastructure). If CM_REDIS_URL is set, jobs are sent to
Celery workers instead (see app/worker.py). Either way the Job table is the source of truth for status."""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from ..core.config import get_settings
from ..db.session import SessionLocal
from ..models import Job

log = logging.getLogger("causalmind.jobs")
HANDLERS: dict = {}
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="cm-job")
MAX_ATTEMPTS = 3


def handler(kind):
    def deco(fn):
        HANDLERS[kind] = fn
        return fn
    return deco


def enqueue(db, org_id: int, kind: str, payload: dict, inline: bool = False) -> Job:
    job = Job(org_id=org_id, kind=kind, payload=payload, status="queued")
    db.add(job)
    db.commit()
    if inline:
        run_job(job.id)
        db.refresh(job)
    elif get_settings().redis_url:
        from ..worker import celery_app
        celery_app.send_task("causalmind.run_job", args=[job.id])
    else:
        _pool.submit(run_job, job.id)
    return job


def run_job(job_id: int):
    """Execute with retries. Each attempt uses its own DB session."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        with SessionLocal() as db:
            job = db.get(Job, job_id)
            if not job:
                return
            job.status, job.attempts, job.started_at = "running", attempt, job.started_at or datetime.now(timezone.utc)
            db.commit()
            try:
                fn = HANDLERS[job.kind]
                result = fn(db, job, job.payload)
                job.status, job.result, job.error, job.finished_at = "done", result or {}, "", datetime.now(timezone.utc)
                db.commit()
                return
            except Exception as e:
                db.rollback()
                from ..core.errors import AppError
                permanent = isinstance(e, AppError)       # validation-type errors will not succeed on retry
                job = db.get(Job, job_id)
                job.error = f"{type(e).__name__}: {e}"[:1000]
                log.warning("job %s attempt %s failed: %s", job_id, attempt, e)
                if permanent or attempt == MAX_ATTEMPTS:
                    job.status, job.finished_at = "failed", datetime.now(timezone.utc)
                    db.commit()
                    return
                job.status = "queued"
                db.commit()
        time.sleep(min(0.2 * 2 ** attempt, 2))      # exponential backoff
