"""Tests for centralized Pydantic Settings configuration."""

import pytest
from pydantic import ValidationError

from testpilot.config import Settings


def test_settings_defaults() -> None:
    """Settings should initialize with sensible Gemini defaults when no env is set."""
    settings = Settings(_env_file=None)

    assert settings.app_name == "TestPilot AI"
    assert settings.environment == "development"
    assert settings.api_port == 8000
    assert settings.llm_provider == "gemini"
    assert settings.gemini_api_key is None
    assert settings.gemini_model == "gemini-3.8-flash"
    assert settings.llm_max_retries == 3
    assert settings.llm_max_output_tokens == 2048
    assert settings.agent_max_steps == 25


def test_settings_env_overrides_and_secret_masking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Environment variables override defaults and mask Gemini API keys."""
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("API_PORT", "9000")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-4-hydrogen")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-secret-value")
    monkeypatch.setenv("LLM_MAX_RETRIES", "5")

    settings = Settings(_env_file=None)

    assert settings.environment == "production"
    assert settings.api_port == 9000
    assert settings.gemini_model == "gemini-4-hydrogen"
    assert settings.llm_max_retries == 5
    assert settings.gemini_api_key is not None
    assert "AIza-test-secret-value" not in str(settings.gemini_api_key)
    assert settings.require_gemini_api_key() == "AIza-test-secret-value"


def test_require_gemini_api_key_rejects_missing_or_placeholder() -> None:
    """require_gemini_api_key raises ValueError when unset or placeholder."""
    unset = Settings(_env_file=None)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        unset.require_gemini_api_key()

    placeholder = Settings(_env_file=None, gemini_api_key="your-gemini-api-key-here")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="placeholder"):
        placeholder.require_gemini_api_key()


def test_settings_validation_rejects_invalid_bounds() -> None:
    """Out-of-range configuration values raise ValidationError."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_port=0)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_temperature=2.5)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_max_retries=20)
