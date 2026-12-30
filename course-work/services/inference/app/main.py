"""FastAPI entry point for the inference service."""

from __future__ import annotations

import datetime as dt
import logging
import time

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, Response

from .agent import AgentResult, run_agent
from .charts import chart_store
from .config import Settings
from .db import (
    fetch_metrics,
    healthcheck_analytics,
    healthcheck_logs,
    parse_window,
)
from .llm import LLMClientError, OllamaClient
from .profiles import (
    PROFILES,
    UnknownProfileError,
    describe_profiles,
    get_profile,
)
from .repository import persist_request
from .schemas import (
    AgentTrace,
    AskRequest,
    AskResponse,
    ChartInfo,
    MetricsResponse,
    ProfileInfo,
    SqlCallInfo,
    TokenUsage,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("inference")

settings = Settings.from_env()
llm = OllamaClient(settings.ollama_base_url, timeout_s=settings.ollama_timeout_s)

app = FastAPI(
    title="RetailRocket Event Analytics Agent",
    description=(
        "A tool-calling agent over the RetailRocket events table. The model proposes "
        "SQL through a guarded run_sql tool; code validates and executes it read-only."
    ),
    version="1.0.0",
)


@app.get("/health", tags=["system"])
def health() -> JSONResponse:
    """Readiness probe used by Docker Compose."""
    checks: dict[str, str] = {}
    healthy = True
    try:
        healthcheck_logs(settings)
        checks["database_logs"] = "ok"
    except Exception as exc:  # pragma: no cover - depends on live services
        checks["database_logs"] = f"error: {type(exc).__name__}"
        healthy = False
    try:
        healthcheck_analytics(settings)
        checks["database_analytics"] = "ok"
    except Exception as exc:  # pragma: no cover - depends on live services
        checks["database_analytics"] = f"error: {type(exc).__name__}"
        healthy = False
    try:
        models = llm.available_models()
        checks["ollama"] = "ok" if settings.ollama_model in models else "model_missing"
        if settings.ollama_model not in models:
            healthy = False
    except LLMClientError as exc:  # pragma: no cover - depends on live services
        checks["ollama"] = f"error: {type(exc).__name__}"
        healthy = False
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={"status": "ok" if healthy else "unavailable", "checks": checks},
    )


@app.get("/api/v1/profiles", response_model=list[ProfileInfo], tags=["inference"])
def list_profiles() -> list[ProfileInfo]:
    """List named inference profiles and their fixed parameters."""
    return [ProfileInfo(**item) for item in describe_profiles(settings.ollama_model)]


@app.post("/api/v1/ask", response_model=AskResponse, tags=["inference"])
def ask(request: AskRequest) -> AskResponse:
    """Run one question through the agent and persist the request trace."""
    profile_name = request.profile or settings.default_profile
    try:
        profile = get_profile(profile_name)
    except UnknownProfileError as exc:
        available = ", ".join(sorted(PROFILES))
        raise HTTPException(
            status_code=400,
            detail=f"Unknown profile {profile_name!r}. Available: {available}",
        ) from exc

    created_at = dt.datetime.now(dt.timezone.utc)
    started = time.perf_counter()
    result: AgentResult = run_agent(
        question=request.question,
        profile=profile,
        settings=settings,
        llm=llm,
    )
    latency_ms = max(0, int(round((time.perf_counter() - started) * 1000)))

    try:
        request_id = persist_request(
            settings=settings,
            request_id=None,
            created_at=created_at,
            question=request.question,
            profile=profile,
            model=settings.ollama_model,
            client=request.client,
            latency_ms=latency_ms,
            result=result,
        )
    except Exception as exc:  # pragma: no cover - depends on live database
        logger.exception("Failed to persist request log")
        raise HTTPException(
            status_code=503,
            detail="Request was processed but its log could not be persisted",
        ) from exc

    logger.info(
        "request_id=%s profile=%s status=%s sql_calls=%d latency_ms=%d",
        request_id,
        profile.name,
        result.status,
        len(result.sql_calls),
        latency_ms,
    )
    return AskResponse(
        request_id=request_id,
        status="ok" if result.status == "ok" else "error",
        answer=result.answer,
        profile=profile.name,
        prompt_version=profile.prompt_version,
        model=settings.ollama_model,
        latency_ms=latency_ms,
        tokens=TokenUsage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
        ),
        llm_calls=result.llm_calls,
        sql_calls=[SqlCallInfo(**call) for call in result.sql_calls],
        charts=[ChartInfo(**chart) for chart in result.charts],
        trace=AgentTrace(messages=result.trace_messages, steps=result.steps),
        error=result.error,
        created_at=created_at.isoformat(),
    )


@app.get(
    "/api/v1/charts/{chart_id}.png",
    tags=["inference"],
    responses={200: {"content": {"image/png": {}}}},
)
def get_chart(chart_id: str) -> Response:
    """Serve a PNG chart generated during a recent request."""
    stored = chart_store.get(chart_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Chart not found or expired")
    return Response(
        content=stored.png,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=300"},
    )


@app.get("/api/v1/metrics", response_model=MetricsResponse, tags=["monitoring"])
def metrics(
    window: str = Query(default="24h", description="1h, 24h, 7d, 30d, or all"),
    include_eval: bool = Query(
        default=False, description="Include evaluation traffic in the metrics"
    ),
) -> MetricsResponse:
    """Return aggregate request metrics calculated from the log table."""
    try:
        parse_window(window)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    data = fetch_metrics(settings, window=window, include_eval=include_eval)
    return MetricsResponse(**data)


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000)
