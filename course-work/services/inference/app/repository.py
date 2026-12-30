"""Persistence of request logs and agent steps."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from .agent import AgentResult
from .config import Settings
from .db import insert_request_log
from .profiles import Profile


def persist_request(
    *,
    settings: Settings,
    request_id: str | None,
    created_at: dt.datetime,
    question: str,
    profile: Profile,
    model: str,
    client: str,
    latency_ms: int,
    result: AgentResult,
) -> str:
    """Write one request and all of its steps, returning the request id."""
    request_id = request_id or str(uuid.uuid4())
    valid_sql = sum(1 for call in result.sql_calls if call["status"] == "valid")
    rejected_sql = sum(1 for call in result.sql_calls if call["status"] == "rejected")
    log: dict[str, Any] = {
        "request_id": request_id,
        "created_at": created_at,
        "question": question,
        "answer": result.answer,
        "status": result.status,
        "profile": profile.name,
        "prompt_version": profile.prompt_version,
        "model": model,
        "client": client,
        "latency_ms": latency_ms,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.total_tokens,
        "llm_calls": result.llm_calls,
        "sql_calls": len(result.sql_calls),
        "valid_sql_calls": valid_sql,
        "rejected_sql_calls": rejected_sql,
        "error": result.error,
    }
    steps = [{**step, "request_id": request_id} for step in result.steps]
    insert_request_log(settings, log=log, steps=steps)
    return request_id
