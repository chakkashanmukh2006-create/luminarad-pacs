"""Structured logging setup with request correlation IDs and secret redaction."""

from __future__ import annotations

import json
import logging
import re
import sys
from contextvars import ContextVar
from datetime import datetime, timezone

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")

# Patterns that should never appear raw in logs
_SECRET_PATTERNS = [
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),  # Google / Gemini API keys
    re.compile(r"(?i)(api[_-]?key|bearer|password|secret)\s*[:=]\s*['\"]?([^\s'\",;]+)"),
]


def redact_sensitive(text: str) -> str:
    """Redact common API key / bearer token patterns from log messages."""
    if not text:
        return text
    sanitized = _SECRET_PATTERNS[0].sub("[REDACTED_KEY]", text)
    sanitized = _SECRET_PATTERNS[1].sub(r"\1=[REDACTED]", sanitized)
    return sanitized


class RequestContextFilter(logging.Filter):
    """Injects `request_id` and redacts sensitive substrings."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_ctx.get("-")
        if isinstance(record.msg, str):
            record.msg = redact_sensitive(record.msg)
        return True


class JsonLogFormatter(logging.Formatter):
    """Minimal structured JSON log formatter (stdlib only)."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": redact_sensitive(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_sensitive(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO", log_format: str = "text") -> logging.Logger:
    """Configure root logger idempotently for LuminaRad PACS."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Avoid duplicating handlers during uvicorn reload or repeated calls
    root.handlers = [h for h in root.handlers if getattr(h, "_luminarad_handler", False)]
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler._luminarad_handler = True  # type: ignore[attr-defined]
        handler.addFilter(RequestContextFilter())
        if log_format.lower() == "json":
            handler.setFormatter(JsonLogFormatter())
        else:
            handler.setFormatter(
                logging.Formatter(
                    fmt="%(asctime)s | %(levelname)-7s | [req=%(request_id)s] %(name)s: %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )
        root.addHandler(handler)

    return logging.getLogger("luminarad")
