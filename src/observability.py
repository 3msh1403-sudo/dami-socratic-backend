from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar


_current_request_id: ContextVar[str | None] = ContextVar("dami_request_id", default=None)


def _safe_error_code(exc: Exception) -> str:
    """Return a bounded category; never include exception text or payloads."""
    name = type(exc).__name__
    return name if name.isidentifier() else "UnknownError"


@contextmanager
def log_stage(name: str, *, request_id: str | None = None, **fields):
    request_id = request_id or _current_request_id.get()
    started = time.perf_counter()
    metadata = " ".join(
        f"{key}={value}" for key, value in fields.items()
        if key.replace("_", "").isalnum()
        and isinstance(value, (str, int, float, bool))
    )
    prefix = f"[DAMI_STAGE] request_id={request_id or '-'} stage={name}"
    suffix = f" {metadata}" if metadata else ""
    print(f"{prefix} status=start{suffix}", flush=True)
    try:
        yield
    except Exception as exc:
        elapsed = round((time.perf_counter() - started) * 1000)
        print(
            f"{prefix} status=error duration_ms={elapsed} "
            f"error_type={_safe_error_code(exc)}{suffix}",
            flush=True,
        )
        raise
    else:
        elapsed = round((time.perf_counter() - started) * 1000)
        print(f"{prefix} status=success duration_ms={elapsed}{suffix}", flush=True)


@contextmanager
def log_request(method: str, path: str):
    request_id = uuid.uuid4().hex
    token = _current_request_id.set(request_id)
    started = time.perf_counter()
    print(
        f"[DAMI_REQUEST] request_id={request_id} method={method} "
        f"path={path} status=start",
        flush=True,
    )
    try:
        yield request_id
    except Exception as exc:
        elapsed = round((time.perf_counter() - started) * 1000)
        status = getattr(exc, "status_code", 500)
        print(
            f"[DAMI_REQUEST] request_id={request_id} status=error "
            f"http_status={status} duration_ms={elapsed} "
            f"error_type={_safe_error_code(exc)}",
            flush=True,
        )
        raise
    else:
        elapsed = round((time.perf_counter() - started) * 1000)
        print(
            f"[DAMI_REQUEST] request_id={request_id} status=success "
            f"http_status=200 duration_ms={elapsed}",
            flush=True,
        )
    finally:
        _current_request_id.reset(token)
