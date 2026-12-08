from __future__ import annotations

import hashlib
import hmac
import re
import time
from datetime import datetime, timezone

import requests

from .config import (
    DAMI_RAG_SHARED_SECRET,
    NONCE_SUPABASE_URL,
    NONCE_SUPABASE_SERVICE_ROLE_KEY,
)

MAX_CLOCK_SKEW_SECONDS = 300
NONCE_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$", re.I)


class RequestAuthError(Exception):
    """Raised when a server-to-server request fails authentication."""


def _network_error_category(exc: requests.RequestException) -> str:
    """Map a network exception to a fixed, non-sensitive diagnostic category."""
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return "connect_timeout"
    if isinstance(exc, requests.exceptions.ReadTimeout):
        return "read_timeout"
    if isinstance(exc, requests.exceptions.SSLError):
        return "tls_error"
    if isinstance(exc, requests.exceptions.ConnectionError):
        return "connection_error"
    if isinstance(exc, requests.exceptions.Timeout):
        return "timeout"
    if isinstance(exc, requests.exceptions.TooManyRedirects):
        return "too_many_redirects"
    return "request_exception"


def _claim_nonce(nonce: str, timestamp: int) -> bool:
    """Atomically claim a nonce in Supabase; duplicate primary keys are rejected."""
    if not NONCE_SUPABASE_URL or not NONCE_SUPABASE_SERVICE_ROLE_KEY:
        raise RequestAuthError("request authentication storage is not configured")

    url = f"{NONCE_SUPABASE_URL}/rest/v1/dami_rag_request_nonces"
    # Supabase's new sb_secret_* keys are opaque API keys, not JWTs.
    # The API gateway can derive the service-role authorization from apikey.
    # Keep the Bearer header only for legacy service_role JWT compatibility.
    headers = {
        "apikey": NONCE_SUPABASE_SERVICE_ROLE_KEY,
        "Content-Type": "application/json",
        "Prefer": "return=minimal",
    }
    if not NONCE_SUPABASE_SERVICE_ROLE_KEY.startswith("sb_secret_"):
        headers["Authorization"] = (
            f"Bearer {NONCE_SUPABASE_SERVICE_ROLE_KEY}"
        )
    expires = datetime.fromtimestamp(
        timestamp + MAX_CLOCK_SKEW_SECONDS, tz=timezone.utc
    ).isoformat()

    # Cleanup is best-effort. The unique primary key remains the replay guard.
    try:
        requests.delete(
            url,
            headers=headers,
            params={"expires_at": f"lt.{datetime.now(timezone.utc).isoformat()}"},
            timeout=4,
        )
    except requests.RequestException:
        pass

    try:
        response = requests.post(
            url,
            headers=headers,
            json={"nonce": nonce, "expires_at": expires},
            timeout=6,
        )
    except requests.RequestException as exc:
        category = _network_error_category(exc)
        # Emit only a fixed category; never log exception text or request data.
        print(f"[DAMI_NONCE_NETWORK] category={category}", flush=True)
        raise RequestAuthError(
            f"request authentication storage unavailable: {category}"
        ) from exc

    if response.status_code in (200, 201, 204):
        return True
    if response.status_code == 409:
        return False
    # Log only a constrained PostgREST error code for diagnosis.
    # Never log response bodies, messages, request data, or credentials.
    error_code = "unknown"
    try:
        payload = response.json()
        candidate = payload.get("code") if isinstance(payload, dict) else None
        if isinstance(candidate, str) and re.fullmatch(r"[A-Z0-9_]{1,32}", candidate):
            error_code = candidate
    except (ValueError, requests.exceptions.JSONDecodeError):
        pass
    print(
        f"[DAMI_NONCE_STORAGE] status_code={response.status_code} "
        f"error_code={error_code}",
        flush=True,
    )
    raise RequestAuthError("request authentication storage rejected the request")


def verify_signed_request(
    *, method: str, path: str, raw_body: bytes,
    timestamp: str | None, nonce: str | None, signature: str | None,
) -> None:
    secret = DAMI_RAG_SHARED_SECRET
    if len(secret) < 32:
        raise RequestAuthError("shared secret is not configured")
    if method != "POST" or path != "/chat":
        raise RequestAuthError("invalid request target")
    if not timestamp or not timestamp.isdigit() or len(timestamp) > 12:
        raise RequestAuthError("invalid timestamp")
    if not nonce or not NONCE_RE.fullmatch(nonce):
        raise RequestAuthError("invalid nonce")
    if not signature or not re.fullmatch(r"[0-9a-f]{64}", signature, re.I):
        raise RequestAuthError("invalid signature")

    request_time = int(timestamp)
    now = int(time.time())
    if abs(now - request_time) > MAX_CLOCK_SKEW_SECONDS:
        raise RequestAuthError("request timestamp expired")

    body_hash = hashlib.sha256(raw_body).hexdigest()
    canonical = f"{method}\n{path}\n{timestamp}\n{nonce}\n{body_hash}"
    expected = hmac.new(
        secret.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(expected, signature.lower()):
        raise RequestAuthError("signature mismatch")

    if not _claim_nonce(nonce, request_time):
        raise RequestAuthError("request replay detected")
