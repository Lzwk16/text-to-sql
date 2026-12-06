"""Structured logs: one JSON object per line on stdout (CloudWatch reads stdout).

Events: ``request`` (every HTTP request), ``chat`` (outcome of /chat), ``step``
(each graph node run, emitted by ``graph._timed``), ``route`` (each routing
decision), plus ``startup``, ``upload``, ``cleanup``, ``schema_cache``,
``embedding_model_load`` and ``error``.

Request-scoped values (request id, thread id, whether questions may be logged)
live in a context variable set by the API, so graph nodes can log without new
arguments. Questions, SQL and raw error text describe the user's data: pass them
through ``private()``, which drops them unless ``logging.log_questions`` is true.
Record outcomes as short labels, never as free text.
"""

import contextvars
import json
import logging
import os
import re
import sys
import uuid
from typing import Any, Dict, Optional

logger = logging.getLogger("text_to_sql")

# A caller's ID (e.g. from a load balancer) is kept only if it is short and plain,
# so client-controlled text is never copied into logs as-is.
_SAFE_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")

_request: contextvars.ContextVar[Dict[str, Any]] = contextvars.ContextVar(
    "text_to_sql_request", default={}
)
# The step currently running: graph._timed starts it, nodes fill it in.
_step: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "text_to_sql_step", default=None
)


_enabled = True

_ENV_SWITCH = "LOGGING_ENABLED"
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def resolve_enabled(configured: bool) -> bool:
    """The master switch: ``LOGGING_ENABLED`` (if set) overrides the config, so a
    deployment can turn logging on or off without a new image."""
    raw = os.environ.get(_ENV_SWITCH)
    if raw is None or not raw.strip():
        return bool(configured)
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"{_ENV_SWITCH} must be true or false, got {raw!r}")


def configure(level: str = "INFO", enabled: bool = True) -> None:
    """``enabled=False`` silences every event; request IDs and timings still work."""
    global _enabled
    _enabled = enabled
    logger.setLevel(level.upper())
    if not any(getattr(h, "_text_to_sql", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler._text_to_sql = True  # added once even if create_app runs again
        logger.addHandler(handler)


def request_id(incoming: Optional[str]) -> str:
    if incoming and _SAFE_ID.fullmatch(incoming):
        return incoming
    return uuid.uuid4().hex


def bind(**values: Any) -> None:
    """Add request-scoped values (request_id, thread_id, log_questions)."""
    _request.set({**_request.get(), **values})


def private(**fields: Any) -> Dict[str, Any]:
    """``fields`` only when question/SQL logging is enabled for this request."""
    return fields if _request.get().get("log_questions") else {}


def log_event(event: str, **fields: Any) -> None:
    if not _enabled:
        return
    ctx = {k: v for k, v in _request.get().items() if k != "log_questions"}
    logger.info(json.dumps({"event": event, **ctx, **fields}, default=str))


def start_step() -> Dict[str, Any]:
    """Begin a step record; ``set_outcome`` fills it in while the node runs."""
    record: Dict[str, Any] = {"outcome": "ok"}
    _step.set(record)
    return record


def set_outcome(outcome: str, **fields: Any) -> None:
    """Record the running step's outcome label and its (non-private) details."""
    record = _step.get()
    if record is not None:
        record["outcome"] = outcome
        record.update(fields)
