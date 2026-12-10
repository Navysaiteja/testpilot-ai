"""Production logging setup with automatic secret redaction."""

import logging

from testpilot.guardrails.sanitization import redact_secrets


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs API keys and bearer tokens from log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            record.args = tuple(
                redact_secrets(arg) if isinstance(arg, str) else arg
                for arg in record.args
            )
        return True


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure application logger with structured format and secret redaction."""
    logger = logging.getLogger("testpilot")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
            )
        )
        handler.addFilter(SecretRedactingFilter())
        logger.addHandler(handler)
    return logger
