"""Application settings, read from environment variables (prefix CM_) or a .env file."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CM_", env_file=".env", extra="ignore")

    app_name: str = "CausalMind"
    environment: str = "development"           # development | test | production
    api_prefix: str = "/api/v1"
    database_url: str = f"sqlite:///{BASE_DIR / 'causalmind.db'}"   # postgresql+psycopg2://user:pw@host/db in prod
    secret_key: str = "dev-only-change-me-dev-only-change-me"   # MUST be overridden in production
    access_token_minutes: int = 60 * 12
    storage_dir: str = str(BASE_DIR / "storage")
    max_upload_mb: int = 25
    allowed_extensions: tuple = (".csv", ".xlsx", ".xls")
    rate_limit_per_minute: int = 240
    auth_rate_limit_per_minute: int = 20
    cors_origins: str = "*"
    redis_url: str | None = None                 # set to enable Celery
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password: str | None = None
    mail_from: str = "no-reply@causalmind.local"
    anthropic_api_key: str | None = None         # enables the LLM-backed investigator
    llm_model: str = "claude-sonnet-5-5"

    @property
    def is_prod(self) -> bool:
        return self.environment == "production"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    if s.is_prod and s.secret_key.startswith("dev-only-change-me"):
        raise RuntimeError("CM_SECRET_KEY must be set in production")
    return s
