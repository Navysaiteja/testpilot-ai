"""Centralized application configuration powered by Pydantic Settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "TestPilot AI"
    app_version: str = "0.1.0"
    environment: Literal["development", "staging", "production", "test"] = "development"
    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # API Server
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_auth_token: SecretStr | None = None
    api_rate_limit_per_minute: int = Field(default=30, ge=1, le=1000)
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ]
    )

    # LLM Provider (Google Gemini via google-genai SDK)
    llm_provider: Literal["gemini"] = "gemini"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = Field(default="gemini-3.8-flash", min_length=1)
    gemini_fallback_model: str | None = Field(default="gemini-3.5-flash-lite")
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_timeout_seconds: int = Field(default=60, ge=1)
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    llm_max_output_tokens: int | None = Field(default=2048, ge=1)
    llm_rpm_limit: int | None = Field(default=10, ge=1, le=10000)
    llm_tpm_limit: int | None = Field(default=200000, ge=1000)
    llm_model_cooldown_seconds: float = Field(default=300.0, ge=0.0)

    # Agent Harness Defaults
    agent_max_steps: int = Field(default=25, ge=1, le=200)
    agent_run_timeout_seconds: int = Field(default=300, ge=1)
    agent_max_total_tokens: int | None = Field(default=None, ge=100)
    context_max_tokens: int = Field(default=4000, ge=256)

    # Persistence
    database_url: str = "sqlite:///./data/testpilot.db"

    def require_gemini_api_key(self) -> str:
        """Return the raw Gemini API key or raise a clear configuration error.

        Validation is deferred until a real API call is requested so offline
        tests and demonstrations can run without credentials.
        """
        if self.gemini_api_key is None:
            raise ValueError(
                "GEMINI_API_KEY is not configured. Set it in your environment or .env file."
            )
        raw_key = self.gemini_api_key.get_secret_value().strip()
        if not raw_key or raw_key == "your-gemini-api-key-here":
            raise ValueError(
                "GEMINI_API_KEY is empty or still set to the placeholder value."
            )
        return raw_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
