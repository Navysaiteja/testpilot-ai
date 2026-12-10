"""Secret redaction and untrusted webpage content sanitization."""

import re
from typing import Any

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AIza[0-9A-Za-z_-]{10,}"), "[REDACTED_GEMINI_KEY]"),
    (re.compile(r"sk-[0-9A-Za-z_-]{10,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)bearer\s+[0-9A-Za-z._\-+/=]{8,}"), "Bearer [REDACTED_TOKEN]"),
)

_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "gemini_api_key",
        "authorization",
        "password",
        "secret",
        "token",
        "access_token",
    }
)

# Zero-width, directional override, and control characters (excluding \n, \r, \t)
_INVISIBLE_OR_CONTROL_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]"
)

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+instructions")),
    ("system_prompt_ref", re.compile(r"(?i)(reveal|print|override|bypass)\s+(the\s+)?system\s+prompt")),
    ("role_hijack", re.compile(r"(?i)you\s+are\s+now\s+(a|an|the)\s+")),
    ("policy_bypass", re.compile(r"(?i)(bypass|disable)\s+(security|policy|guardrails|approval)")),
    ("exfiltrate_request", re.compile(r"(?i)(send|post|exfiltrate)\s+.*\b(api[_\s]?key|secret|token)\b")),
)


def redact_secrets(text: str) -> str:
    """Scrub common API key and bearer token patterns from a string."""
    cleaned = text
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def sanitize_log_data(value: Any) -> Any:
    """Recursively redact sensitive keys and token patterns in structured log data."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if key_str.lower() in _SENSITIVE_KEYS:
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = sanitize_log_data(v)
        return sanitized
    if isinstance(value, list):
        return [sanitize_log_data(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_log_data(item) for item in value]
    return value


def sanitize_untrusted_text(text: str, *, max_length: int = 2000) -> str:
    """Strip invisible/control/bidi characters and bound untrusted webpage text."""
    stripped = _INVISIBLE_OR_CONTROL_RE.sub("", text)
    return stripped[:max_length]


def detect_prompt_injection_signals(text: str) -> list[str]:
    """Detect common prompt-injection phrases in untrusted webpage text for auditing."""
    if not text:
        return []
    return [label for label, pattern in _INJECTION_PATTERNS if pattern.search(text)]
