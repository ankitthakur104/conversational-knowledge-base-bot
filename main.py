"""A small, production-minded RAG API for the portfolio knowledge-assistant demo."""

from __future__ import annotations

import os
import re
import time
from collections import Counter, OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import AsyncOpenAI
from pydantic import BaseModel, Field


@dataclass(frozen=True)
class KnowledgeDocument:
    id: str
    title: str
    category: str
    content: str


KNOWLEDGE_BASE = (
    KnowledgeDocument(
        "remote-work",
        "Remote Work Policy",
        "People",
        "Full-time employees may work remotely after 90 days. The home-office allowance is $1,500 once, plus $500 each year for peripherals. Internet reimbursement is up to $80 per month with a receipt.",
    ),
    KnowledgeDocument(
        "security-incident",
        "Incident Response Runbook",
        "Security",
        "P0 incidents require response within 5 minutes and resolution within 2 hours. Escalate from primary on-call to secondary, then VPE after 30 minutes and CTO after 45 minutes for a P0.",
    ),
    KnowledgeDocument(
        "database-migrations",
        "Database Migration Runbook",
        "Engineering",
        "Every migration needs a rollback plan. CI checks schema drift, staging runs migrations before deployment, and production changes use a Saturday 02:00–04:00 UTC maintenance window. Migrations must remain backward-compatible for two releases.",
    ),
    KnowledgeDocument(
        "onboarding",
        "Engineering Onboarding Checklist",
        "People",
        "New engineers receive GitHub, AWS IAM, Datadog, PagerDuty, Linear and Slack access. They clone the engineering setup repository, run the bootstrap script, and receive a buddy-reviewed starter issue in week two.",
    ),
    KnowledgeDocument(
        "gdpr",
        "GDPR Data Governance Policy",
        "Compliance",
        "Inactive customer records are pseudonymized two years after the last login. Support logs are retained for one year after resolution. Right-to-erasure requests are completed within 30 days. EU customer data remains in eu-west-1.",
    ),
    KnowledgeDocument(
        "finance-q4",
        "Q4 Finance Plan",
        "Finance",
        "The Q4 revenue target is $12.4M. At week 10, attainment is $9.8M, or 79% of plan. The current run-rate projects $11.9M; three enterprise opportunities worth $2.1M are in final negotiation.",
    ),
)

MAX_SESSIONS = 500
MAX_HISTORY_MESSAGES = 8
MIN_RETRIEVAL_SCORE = 0.08
TOKEN_PATTERN = re.compile(r"[a-z0-9]{2,}")


class ChatRequest(BaseModel):
    session_id: UUID
    message: Annotated[str, Field(min_length=2, max_length=2_000)]


class Source(BaseModel):
    id: str
    title: str
    category: str
    excerpt: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    confidence: float = Field(ge=0, le=1)
    used_fallback: bool
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    llm_configured: bool
    active_sessions: int


sessions: OrderedDict[str, list[dict[str, str]]] = OrderedDict()
openai_client: AsyncOpenAI | None = None


def tokenize(value: str) -> set[str]:
    return set(TOKEN_PATTERN.findall(value.lower()))


def retrieve(query: str, limit: int = 3) -> list[tuple[KnowledgeDocument, float]]:
    query_tokens = tokenize(query)
    ranked: list[tuple[KnowledgeDocument, float]] = []
    for document in KNOWLEDGE_BASE:
        document_tokens = tokenize(f"{document.title} {document.category} {document.content}")
        # Jaccard scoring is deliberately simple and transparent for this starter project.
        score = len(query_tokens & document_tokens) / max(len(query_tokens | document_tokens), 1)
        ranked.append((document, score))
    return sorted(ranked, key=lambda item: item[1], reverse=True)[:limit]


def source_for(document: KnowledgeDocument, score: float) -> Source:
    return Source(
        id=document.id,
        title=document.title,
        category=document.category,
        excerpt=document.content[:190] + ("…" if len(document.content) > 190 else ""),
        score=round(score, 3),
    )


def add_to_history(session_id: str, role: str, content: str) -> None:
    history = sessions.setdefault(session_id, [])
    history.append({"role": role, "content": content})
    del history[:-MAX_HISTORY_MESSAGES]
    sessions.move_to_end(session_id)
    while len(sessions) > MAX_SESSIONS:
        sessions.popitem(last=False)


async def generate_answer(message: str, context: str, history: list[dict[str, str]]) -> str:
    if openai_client is None:
        return ""
    completion = await openai_client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0.15,
        max_tokens=500,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an enterprise knowledge assistant. Answer only from the supplied context. "
                    "If the context is insufficient, say so plainly. Never invent policies, figures, or sources."
                ),
            },
            *history,
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {message}"},
        ],
    )
    return completion.choices[0].message.content or ""


@asynccontextmanager
async def lifespan(_: FastAPI):
    global openai_client
    api_key = os.getenv("OPENAI_API_KEY")
    openai_client = AsyncOpenAI(api_key=api_key) if api_key else None
    yield
    if openai_client:
        await openai_client.close()


app = FastAPI(title="Knowledge Assistant API", version="2.0.0", lifespan=lifespan)
allowed_origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000,http://localhost:8080,http://127.0.0.1:8080").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    started = time.perf_counter()
    message = payload.message.strip()
    ranked_documents = retrieve(message)
    sources = [source_for(document, score) for document, score in ranked_documents if score >= MIN_RETRIEVAL_SCORE]
    if not sources:
        return ChatResponse(
            answer="I don't have a grounded answer for that in this knowledge base yet.",
            sources=[],
            confidence=0,
            used_fallback=True,
            latency_ms=round((time.perf_counter() - started) * 1000),
        )

    session_id = str(payload.session_id)
    history = sessions.get(session_id, [])[-MAX_HISTORY_MESSAGES:]
    context = "\n\n".join(f"[{document.title}]\n{document.content}" for document, _ in ranked_documents)
    try:
        answer = await generate_answer(message, context, history)
    except Exception as exc:  # Do not expose provider internals to the client.
        raise HTTPException(status_code=503, detail="The language model is temporarily unavailable.") from exc

    used_fallback = not answer
    if used_fallback:
        answer = f"From {sources[0].title}: {sources[0].excerpt}"
    add_to_history(session_id, "user", message)
    add_to_history(session_id, "assistant", answer)
    confidence = min(0.98, round(0.45 + sources[0].score * 3, 2))
    return ChatResponse(
        answer=answer,
        sources=sources,
        confidence=confidence,
        used_fallback=used_fallback,
        latency_ms=round((time.perf_counter() - started) * 1000),
    )


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="online", llm_configured=openai_client is not None, active_sessions=len(sessions))


@app.get("/", include_in_schema=False)
async def root() -> dict[str, str]:
    return {"message": "Knowledge Assistant API. Open /docs for the API schema."}
