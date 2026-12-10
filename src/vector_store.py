from __future__ import annotations

import requests

from .observability import log_stage
from .config import (
    VECTOR_SUPABASE_URL,
    VECTOR_SUPABASE_SERVICE_ROLE_KEY,
    SUPABASE_RPC_NAME,
    REQUEST_TIMEOUT,
)


def match_documents(
    query_embedding: list[float],
    *,
    match_count: int = 3,
    filter_metadata: dict | None = None,
    match_threshold: float = 0.0,
) -> list[dict]:
    """
    Call the existing Supabase RPC:
    match_dami_documents(query_embedding, match_count,
                         filter_metadata, match_threshold)

    This module does not create tables, indexes, embeddings, or vector stores.
    It only searches the already-populated Dami database.
    """
    if not query_embedding:
        return []
    if not VECTOR_SUPABASE_URL or not VECTOR_SUPABASE_SERVICE_ROLE_KEY:
        raise RuntimeError("Supabase server credentials are not configured.")

    url = f"{VECTOR_SUPABASE_URL}/rest/v1/rpc/{SUPABASE_RPC_NAME}"
    headers = {
        "apikey": VECTOR_SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {VECTOR_SUPABASE_SERVICE_ROLE_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    body = {
        "query_embedding": query_embedding,
        "match_count": max(1, min(int(match_count), 20)),
        "filter_metadata": filter_metadata or {},
        "match_threshold": float(match_threshold),
    }

    with log_stage("supabase_vector_rpc", rpc=SUPABASE_RPC_NAME, match_count=body["match_count"]):
        response = requests.post(
            url,
            headers=headers,
            json=body,
            timeout=REQUEST_TIMEOUT,
        )
        if not response.ok:
            # Do not log Supabase response bodies; they may contain sensitive details.
            raise RuntimeError(f"Supabase RPC failed with HTTP {response.status_code}.")

        result = response.json()
        if not isinstance(result, list):
            raise RuntimeError("Supabase RPC returned an unexpected response.")

    print(
        f"[DAMI_RETRIEVAL] rpc={SUPABASE_RPC_NAME} status=success "
        f"http_status={response.status_code} result_count={len(result)}",
        flush=True,
    )
    return result
