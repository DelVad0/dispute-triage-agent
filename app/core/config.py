"""Centralized application settings loaded from environment / .env."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration validated at startup."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PostgreSQL (pgvector + operational tables)
    database_url: str

    # Google Cloud / Vertex AI (multi-region "eu" for GDPR data residency)
    gcp_project_id: str
    gcp_location: str = "eu"
    embedding_model: str = "gemini-embedding-2"
    embedding_dimensions: int = 768
    llm_model: str = "gemini-3.8-flash"

    # Langfuse observability (optional in unit tests; enabled when both keys are set)
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"

    # Per-IP sliding-window rate limiting for triage endpoints
    rate_limit_per_minute: int = 15
    rate_limit_window_seconds: int = 60

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance so .env is parsed only once."""
    return Settings()
