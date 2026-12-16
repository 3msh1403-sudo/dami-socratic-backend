from __future__ import annotations

from typing import Literal
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ValidationError

from src.config import CORS_ORIGINS, validate_settings
from src.orchestration import handle_question
from src.request_auth import RequestAuthError, verify_signed_request
from src.observability import log_request, log_stage

app = FastAPI(title="Dami Socratic RAG API", version="1.2.0",
              description="Private HMAC-authenticated Dami Socratic RAG API.")

app.add_middleware(
    CORSMiddleware, allow_origins=CORS_ORIGINS, allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "x-dami-timestamp", "x-dami-nonce", "x-dami-signature"],
)

class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    topic_memory: str = Field(default="", max_length=6000)
    conversation_history: list[HistoryMessage] = Field(default_factory=list, max_length=12)

class ChatResponse(BaseModel):
    answer: str
    topic_memory: str | None = None

@app.get("/")
def root():
    return {"service": "Dami Socratic RAG", "status": "online"}

@app.get("/health")
def health():
    try:
        validate_settings()
        return {"status": "ok", "configuration": "present"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

@app.post("/chat", response_model=ChatResponse)
async def chat(request: Request):
    with log_request(request.method, request.url.path) as request_id:
        with log_stage("read_body", request_id=request_id):
            raw_body = await request.body()
            if not raw_body or len(raw_body) > 32 * 1024:
                raise HTTPException(status_code=413, detail="Invalid request body.")
        try:
            with log_stage("request_auth_and_nonce", request_id=request_id):
                verify_signed_request(method=request.method, path=request.url.path, raw_body=raw_body,
                    timestamp=request.headers.get("x-dami-timestamp"), nonce=request.headers.get("x-dami-nonce"),
                    signature=request.headers.get("x-dami-signature"))
        except RequestAuthError as exc:
            reason = str(exc)
            categories = {
                "shared secret is not configured": "shared_secret_not_configured",
                "request authentication storage is not configured": "nonce_storage_not_configured",
                "request authentication storage unavailable": "nonce_storage_unavailable",
                "request authentication storage rejected the request": "nonce_storage_rejected",
                "request replay detected": "nonce_replay_detected", "signature mismatch": "signature_mismatch",
                "request timestamp expired": "timestamp_expired", "invalid timestamp": "invalid_timestamp",
                "invalid nonce": "invalid_nonce", "invalid signature": "invalid_signature",
                "invalid request target": "invalid_request_target",
            }
            diagnostic = categories.get(reason, "request_auth_rejected")
            print(f"[DAMI_AUTH_DIAGNOSTIC] category={diagnostic}", flush=True)
            status = 503 if ("not configured" in reason or "unavailable" in reason) else 401
            raise HTTPException(status_code=status, detail="Request authentication failed.")
        with log_stage("parse_payload", request_id=request_id):
            try:
                payload = ChatRequest.model_validate_json(raw_body)
            except ValidationError:
                raise HTTPException(status_code=422, detail="Invalid chat payload.")
        try:
            with log_stage("orchestration", request_id=request_id):
                answer, topic_memory = handle_question(
                    payload.question, topic_memory=payload.topic_memory,
                    conversation_history=[item.model_dump() for item in payload.conversation_history],
                    request_id=request_id, return_memory=True,
                )
            return ChatResponse(answer=answer, topic_memory=topic_memory)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid question.")
        except Exception as exc:
            print(f"[DAMI_CHAT_ERROR] request_id={request_id} error_type={type(exc).__name__}", flush=True)
            raise HTTPException(status_code=502, detail="در پردازش پیام مشکلی پیش آمد. لطفاً کمی بعد دوباره تلاش کن.")
