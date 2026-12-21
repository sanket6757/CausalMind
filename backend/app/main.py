import logging
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from .core import errors
from .core.config import get_settings
from .core.logging import new_request_id, request_id_var, setup_logging
from .core.security import limiter

log = logging.getLogger("causalmind.access")


def create_app() -> FastAPI:
    s = get_settings()
    setup_logging()
    app = FastAPI(title=s.app_name, version="1.0.0", docs_url="/api/docs", openapi_url="/api/openapi.json",
                  description="Causal intelligence platform: data, ML, causal inference, experiments, AI investigation.")
    errors.install(app)
    origins = [o.strip() for o in s.cors_origins.split(",")]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                       allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def middleware(request: Request, call_next):
        rid = request.headers.get("x-request-id") or new_request_id()
        request_id_var.set(rid)
        ip = request.client.host if request.client else "?"
        t0 = time.perf_counter()
        if request.url.path.startswith(s.api_prefix) and not limiter.allow(f"ip:{ip}", s.rate_limit_per_minute):
            resp = JSONResponse(errors.body("rate_limited", "Too many requests"), status_code=429, headers={"Retry-After": "60"})
        else:
            resp = await call_next(request)
        resp.headers["X-Request-ID"] = rid
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' https://cdn.plot.ly 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'")
        log.info("%s %s -> %s %.0fms", request.method, request.url.path, resp.status_code, (time.perf_counter() - t0) * 1000)
        return resp

    from .api.v1 import router as v1
    app.include_router(v1, prefix=s.api_prefix)

    @app.get("/health")
    def health():
        return {"status": "ok", "version": app.version}

    def ensure_schema():
        """First run convenience: create the schema if the database is empty (otherwise use `alembic upgrade head`)."""
        from sqlalchemy import inspect
        from .db.session import engine
        if "users" in inspect(engine).get_table_names():
            return
        from alembic import command
        from alembic.config import Config
        backend = Path(__file__).resolve().parents[1]
        cfg = Config(str(backend / "alembic.ini"))
        cfg.set_main_option("script_location", str(backend / "alembic"))
        command.upgrade(cfg, "head")
        logging.getLogger("causalmind").info("Database initialised")
    app.router.on_startup.append(ensure_schema)

    static = Path(__file__).resolve().parents[2] / "frontend"
    if static.exists():
        app.mount("/", StaticFiles(directory=static, html=True), name="frontend")
    return app


app = create_app()
