"""Structured logging setup with automatic secret redaction."""

from __future__ import annotations

import logging
import re

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"(?i)bearer\s+[0-9A-Za-z._\-]{16,}"),
    re.compile(r"(?i)gemini_api_key\s*=\s*\S+"),
)


def redact_secrets(text: str) -> str:
    """Scrub potential API keys or bearer tokens from log strings."""
    sanitized = text
    for pattern in _SECRET_PATTERNS:
        sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized


class SecretRedactionFilter(logging.Filter):
    """Logging filter that redacts secrets before records reach handlers."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Sanitize record message and string arguments in place."""
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(arg) if isinstance(arg, str) else arg for arg in record.args
                )
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure root structured logging once with secret redaction."""
    root = logging.getLogger()
    if not root.handlers:
        handler: logging.Handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(SecretRedactionFilter())
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            handler.addFilter(SecretRedactionFilter())
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
