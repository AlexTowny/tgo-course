"""Pydantic request and response models for the inference HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    """A user question sent to the agent."""

    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=1000)
    profile: str | None = Field(default=None, description="Configured inference profile")
    client: Literal["ui", "api", "eval"] = "api"


class TokenUsage(BaseModel):
    """Token counts summed over all LLM calls of one request."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class SqlCallInfo(BaseModel):
    """One call of the run_sql tool made by the model."""

    query: str
    status: Literal["valid", "rejected", "error"]
    error: str | None = None
    duration_ms: int
    row_count: int | None = None
    truncated: bool | None = None
    columns: list[str] = Field(default_factory=list)
    preview: list[dict[str, Any]] = Field(default_factory=list)


class ChartInfo(BaseModel):
    """One generated chart attached to an agent response."""

    id: str
    title: str
    chart_type: Literal["bar", "line", "scatter"]
    x: str
    y: str
    hue: str | None = None
    rows_used: int
    url: str
    markdown: str


class TraceToolCall(BaseModel):
    """One tool call emitted by the model."""

    name: str
    arguments: Any = None


class TraceMessage(BaseModel):
    """One message in the complete LLM conversation trace."""

    role: str
    content: str | None = None
    tool_name: str | None = None
    tool_calls: list[TraceToolCall] = Field(default_factory=list)


class AgentTrace(BaseModel):
    """Complete conversation messages and execution steps for one request."""

    messages: list[TraceMessage] = Field(default_factory=list)
    steps: list[dict[str, Any]] = Field(default_factory=list)


class AskResponse(BaseModel):
    """Structured agent response with tool trace and usage information."""

    request_id: str
    status: Literal["ok", "error"]
    answer: str | None
    profile: str
    prompt_version: str
    model: str
    latency_ms: int
    tokens: TokenUsage
    llm_calls: int
    sql_calls: list[SqlCallInfo]
    charts: list[ChartInfo] = Field(default_factory=list)
    trace: AgentTrace | None = None
    error: str | None = None
    created_at: str


class ProfileInfo(BaseModel):
    """Public description of a configured inference profile."""

    name: str
    description: str
    prompt_version: str
    temperature: float
    top_p: float
    max_tool_rounds: int
    num_ctx: int
    max_output_tokens: int
    think: bool
    model: str


class MetricsResponse(BaseModel):
    """Current service metrics calculated from query logs."""

    window: str
    include_eval: bool
    total_requests: int
    successful_requests: int
    failed_requests: int
    success_rate: float | None
    failure_rate: float | None
    avg_latency_ms: float | None
    p95_latency_ms: float | None
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int
    total_sql_calls: int
    valid_sql_calls: int
    invalid_sql_calls: int
    valid_query_rate: float | None
    guardrail_rejections: int
    avg_llm_calls: float | None
    avg_sql_calls: float | None
