"""Hand-written tool-calling loop for the event analytics agent."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import psycopg

from .charts import ChartError, chart_store, render_chart
from .config import Settings
from .db import run_readonly_select, serialize_tool_result
from .llm import LLMClientError, OllamaClient
from .profiles import Profile
from .prompts import get_system_prompt
from .sql_guard import SqlGuardError, validate_sql

RUN_SQL_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_sql",
        "description": (
            "Execute exactly one read-only PostgreSQL/Greenplum SELECT query against "
            "analytics.events, analytics.item_prices, analytics.item_categories, or "
            "analytics.item_properties and return a JSON object with columns, rows, "
            "and a truncated flag. WITH ... SELECT is allowed. Any other statement "
            "is rejected."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "A single SELECT query using schema analytics and the available "
                        "analytics tables."
                    ),
                }
            },
            "required": ["query"],
        },
    },
}

GENERATE_CHART_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "generate_chart",
        "description": (
            "Run one read-only SELECT query and render a simple chart with seaborn "
            "(bar, line, or scatter) from the query result. Use this when the user asks "
            "for a chart, plot, graph, or visualization. The generated PNG chart is "
            "attached to the final answer automatically. Pass the query that returns "
            "the aggregated columns to plot, chart_type, x and y column names, and "
            "optionally hue, title, x_label, and y_label."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A single read-only SELECT query returning the data to plot.",
                },
                "chart_type": {
                    "type": "string",
                    "enum": ["bar", "line", "scatter"],
                    "description": "Chart kind: bar, line, or scatter.",
                },
                "x": {
                    "type": "string",
                    "description": "Column name for the x-axis.",
                },
                "y": {
                    "type": "string",
                    "description": "Numeric column name for the y-axis.",
                },
                "hue": {
                    "type": "string",
                    "description": "Optional column name used to color/group the data.",
                },
                "title": {
                    "type": "string",
                    "description": "Optional chart title.",
                },
                "x_label": {
                    "type": "string",
                    "description": "Optional x-axis label.",
                },
                "y_label": {
                    "type": "string",
                    "description": "Optional y-axis label.",
                },
            },
            "required": ["query", "chart_type", "x", "y"],
        },
    },
}

TOOLS = [RUN_SQL_TOOL, GENERATE_CHART_TOOL]

_FINAL_INSTRUCTION = (
    "The SQL and chart tools are no longer available. Using only the tool results already "
    "in this conversation, give the final answer to the original question now. Format "
    "the answer in Markdown and follow the required answer format exactly."
)

@dataclass
class AgentResult:
    """Outcome of one agent run, including the full tool trace."""

    answer: str | None
    status: str
    error: str | None
    sql_calls: list[dict[str, Any]] = field(default_factory=list)
    charts: list[dict[str, Any]] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    trace_messages: list[dict[str, Any]] = field(default_factory=list)
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _short_error(message: str, limit: int = 600) -> str:
    collapsed = " ".join(message.split())
    return collapsed[:limit]


class _StepRecorder:
    """Collects step rows and SQL call details for one request."""

    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []
        self.sql_calls: list[dict[str, Any]] = []
        self.charts: list[dict[str, Any]] = []
        self._next_step_no = 1

    def add(self, **fields: Any) -> dict[str, Any]:
        step = {
            "step_no": self._next_step_no,
            "kind": fields.get("kind", "llm"),
            "tool_name": fields.get("tool_name"),
            "sql_text": fields.get("sql_text"),
            "sql_status": fields.get("sql_status"),
            "error": fields.get("error"),
            "duration_ms": int(fields.get("duration_ms", 0)),
            "prompt_tokens": int(fields.get("prompt_tokens", 0)),
            "completion_tokens": int(fields.get("completion_tokens", 0)),
        }
        self._next_step_no += 1
        self.steps.append(step)
        return step


def _parse_arguments(raw_arguments: Any) -> dict[str, Any] | None:
    if isinstance(raw_arguments, dict):
        return raw_arguments
    if isinstance(raw_arguments, str):
        try:
            parsed = json.loads(raw_arguments)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _serialize_tool_call(tool_call: Any) -> dict[str, Any]:
    function = _field(tool_call, "function")
    raw_arguments = _field(function, "arguments")
    parsed = _parse_arguments(raw_arguments)
    if parsed is not None:
        arguments: Any = parsed
    elif isinstance(raw_arguments, (str, type(None))):
        arguments = raw_arguments
    else:
        arguments = str(raw_arguments)
    return {
        "name": _field(function, "name") or "",
        "arguments": arguments,
    }


def _serialize_assistant_message(message: Any) -> dict[str, Any]:
    tool_calls = _field(message, "tool_calls") or []
    return {
        "role": _field(message, "role") or "assistant",
        "content": _field(message, "content"),
        "tool_calls": [_serialize_tool_call(tool_call) for tool_call in tool_calls],
    }


def _execute_run_sql(
    arguments: dict[str, Any] | None,
    recorder: _StepRecorder,
    settings: Settings,
) -> tuple[str, bool]:
    """Validate, execute, and log one run_sql call.

    Returns the JSON string sent back to the model and whether it was a valid call.
    """
    started = time.perf_counter()
    query = arguments.get("query") if arguments else None
    if not isinstance(query, str):
        duration_ms = int((time.perf_counter() - started) * 1000)
        error = "run_sql requires a string argument named 'query'"
        recorder.add(
            kind="tool",
            tool_name="run_sql",
            sql_text=json.dumps(arguments, ensure_ascii=False) if arguments else None,
            sql_status="rejected",
            error=error,
            duration_ms=duration_ms,
        )
        recorder.sql_calls.append(
            {
                "query": "",
                "status": "rejected",
                "error": error,
                "duration_ms": duration_ms,
                "row_count": None,
                "truncated": None,
                "columns": [],
                "preview": [],
            }
        )
        return (
            json.dumps(
                {"ok": False, "error_type": "guardrail_rejected", "message": error},
                ensure_ascii=False,
            ),
            False,
        )

    try:
        guard_result = validate_sql(query, max_chars=settings.sql_query_max_chars)
    except SqlGuardError as exc:
        duration_ms = int((time.perf_counter() - started) * 1000)
        error = str(exc)
        recorder.add(
            kind="tool",
            tool_name="run_sql",
            sql_text=query,
            sql_status="rejected",
            error=error,
            duration_ms=duration_ms,
        )
        recorder.sql_calls.append(
            {
                "query": query,
                "status": "rejected",
                "error": error,
                "duration_ms": duration_ms,
                "row_count": None,
                "truncated": None,
                "columns": [],
                "preview": [],
            }
        )
        return (
            json.dumps(
                {
                    "ok": False,
                    "error_type": "guardrail_rejected",
                    "message": f"Query rejected by guardrail: {error}. Only a single SELECT statement is allowed.",
                },
                ensure_ascii=False,
            ),
            False,
        )

    normalized_sql = guard_result.normalized_sql
    try:
        columns, rows, truncated = run_readonly_select(normalized_sql, settings)
    except psycopg.Error as exc:
        duration_ms = int((time.perf_counter() - started) * 1000)
        error = _short_error(str(exc)) or type(exc).__name__
        recorder.add(
            kind="tool",
            tool_name="run_sql",
            sql_text=query,
            sql_status="error",
            error=error,
            duration_ms=duration_ms,
        )
        recorder.sql_calls.append(
            {
                "query": query,
                "status": "error",
                "error": error,
                "duration_ms": duration_ms,
                "row_count": None,
                "truncated": None,
                "columns": [],
                "preview": [],
            }
        )
        return (
            json.dumps(
                {
                    "ok": False,
                    "error_type": "sql_error",
                    "message": error,
                    "hint": (
                    "Fix the SQL and try again. Use only the analytics tables and "
                    "PostgreSQL syntax."
                ),
                },
                ensure_ascii=False,
            ),
            False,
        )

    duration_ms = int((time.perf_counter() - started) * 1000)
    result_text = serialize_tool_result(
        columns, rows, truncated, settings.sql_result_max_chars
    )
    recorder.add(
        kind="tool",
        tool_name="run_sql",
        sql_text=query,
        sql_status="valid",
        error=None,
        duration_ms=duration_ms,
    )
    recorder.sql_calls.append(
        {
            "query": query,
            "status": "valid",
            "error": None,
            "duration_ms": duration_ms,
            "row_count": len(rows),
            "truncated": truncated,
            "columns": columns,
            "preview": rows[:10],
        }
    )
    return result_text, True


def _execute_generate_chart(
    arguments: dict[str, Any] | None,
    recorder: _StepRecorder,
    settings: Settings,
) -> str:
    """Validate a query, render a simple seaborn chart, and return JSON to the model."""
    started = time.perf_counter()
    args = arguments or {}
    query = args.get("query")
    raw_for_log = json.dumps(arguments, ensure_ascii=False) if arguments else None

    def fail(error_type: str, message: str, *, sql_status: str | None = None, error: str | None = None) -> str:
        duration_ms = int((time.perf_counter() - started) * 1000)
        recorder.add(
            kind="tool",
            tool_name="generate_chart",
            sql_text=query if isinstance(query, str) else raw_for_log,
            sql_status=sql_status,
            error=error if error is not None else message,
            duration_ms=duration_ms,
        )
        return json.dumps(
            {"ok": False, "error_type": error_type, "message": message},
            ensure_ascii=False,
        )

    if not isinstance(query, str):
        return fail(
            "invalid_arguments",
            "generate_chart requires a string argument named 'query'",
            sql_status="rejected",
        )

    try:
        guard_result = validate_sql(query, max_chars=settings.sql_query_max_chars)
    except SqlGuardError as exc:
        error = str(exc)
        return fail(
            "guardrail_rejected",
            f"Query rejected by guardrail: {error}. Only a single SELECT statement is allowed.",
            sql_status="rejected",
            error=error,
        )

    normalized_sql = guard_result.normalized_sql
    try:
        columns, rows, truncated = run_readonly_select(normalized_sql, settings)
    except psycopg.Error as exc:
        error = _short_error(str(exc)) or type(exc).__name__
        return fail(
            "sql_error",
            f"{error}. Fix the SQL and try again.",
            sql_status="error",
            error=error,
        )

    if truncated:
        return fail(
            "chart_error",
            (
                "The query returned more rows than the chart limit; aggregate the query "
                "so every plotted point is present in the result."
            ),
            sql_status="valid",
        )

    chart_type = args.get("chart_type")
    x = args.get("x")
    y = args.get("y")
    hue = args.get("hue")
    title = args.get("title")
    x_label = args.get("x_label")
    y_label = args.get("y_label")
    for name, value in (
        ("chart_type", chart_type),
        ("x", x),
        ("y", y),
    ):
        if not isinstance(value, str) or not value.strip():
            return fail(
                "invalid_arguments",
                f"generate_chart requires a non-empty string argument named {name!r}",
                sql_status="valid",
            )
    for name, value in (
        ("hue", hue),
        ("title", title),
        ("x_label", x_label),
        ("y_label", y_label),
    ):
        if value is not None and not isinstance(value, str):
            return fail(
                "invalid_arguments",
                f"generate_chart argument {name!r} must be a string when provided",
                sql_status="valid",
            )

    try:
        png, metadata = render_chart(
            columns,
            rows,
            chart_type=chart_type,
            x=x,
            y=y,
            hue=hue,
            title=title,
            x_label=x_label,
            y_label=y_label,
        )
    except ChartError as exc:
        error = str(exc)
        return fail("chart_error", error, sql_status="valid", error=error)

    public_metadata = chart_store.save(png, metadata)
    recorder.charts.append(public_metadata)
    duration_ms = int((time.perf_counter() - started) * 1000)
    recorder.add(
        kind="tool",
        tool_name="generate_chart",
        sql_text=query,
        sql_status="valid",
        error=None,
        duration_ms=duration_ms,
    )
    return json.dumps(
        {
            "ok": True,
            "message": (
                "Chart generated successfully and will be attached to the final answer "
                "automatically. Return a concise Markdown answer; you may refer to the chart."
            ),
            "chart": public_metadata,
        },
        ensure_ascii=False,
    )


def _attach_chart_markdown(answer: str, charts: list[dict[str, Any]]) -> str:
    """Ensure every generated chart is attached to the final Markdown answer."""
    final_answer = (answer or "").strip()
    missing: list[str] = []
    for chart in charts:
        markdown = chart.get("markdown")
        url = chart.get("url")
        if not markdown:
            continue
        if url and url in final_answer:
            continue
        missing.append(markdown)
    if missing:
        if final_answer:
            final_answer += "\n\n"
        final_answer += "\n\n".join(missing)
    return final_answer


def run_agent(
    *,
    question: str,
    profile: Profile,
    settings: Settings,
    llm: OllamaClient,
) -> AgentResult:
    """Run the tool-calling loop and return a structured result.

    The model is the only component that chooses SQL. Code enforces the guardrail,
    executes the query under the read-only database role, and logs every attempt.
    """
    recorder = _StepRecorder()
    system_prompt = get_system_prompt(profile.prompt_version)
    messages: list[Any] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    trace_messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt, "tool_calls": []},
        {"role": "user", "content": question, "tool_calls": []},
    ]
    options: dict[str, Any] = {
        "temperature": profile.temperature,
        "top_p": profile.top_p,
        "num_ctx": profile.num_ctx,
        "num_predict": profile.max_output_tokens,
    }

    llm_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    sql_calls: list[dict[str, Any]] = recorder.sql_calls
    charts: list[dict[str, Any]] = recorder.charts

    def call_model(*, allow_tools: bool) -> Any:
        nonlocal llm_calls, prompt_tokens, completion_tokens
        started = time.perf_counter()
        try:
            response = llm.chat(
                model=settings.ollama_model,
                messages=messages,
                tools=TOOLS if allow_tools else None,
                think=profile.think,
                options=options,
            )
        except LLMClientError as exc:
            duration_ms = int((time.perf_counter() - started) * 1000)
            recorder.add(
                kind="llm",
                duration_ms=duration_ms,
                error=_short_error(str(exc)),
            )
            raise
        duration_ms = int((time.perf_counter() - started) * 1000)
        p_tokens = int(getattr(response, "prompt_eval_count", 0) or 0)
        c_tokens = int(getattr(response, "eval_count", 0) or 0)
        llm_calls += 1
        prompt_tokens += p_tokens
        completion_tokens += c_tokens
        recorder.add(
            kind="llm",
            duration_ms=duration_ms,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
        )
        return response

    try:
        for _ in range(profile.max_tool_rounds):
            response = call_model(allow_tools=True)
            message = response.message
            trace_messages.append(_serialize_assistant_message(message))
            content = (_field(message, "content") or "").strip()
            tool_calls = _field(message, "tool_calls") or []

            if not tool_calls:
                if content:
                    return AgentResult(
                        answer=_attach_chart_markdown(content, charts),
                        status="ok",
                        error=None,
                        sql_calls=sql_calls,
                        charts=charts,
                        steps=recorder.steps,
                        trace_messages=trace_messages,
                        llm_calls=llm_calls,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
                raise LLMClientError("Model returned neither content nor tool calls")

            messages.append(message)
            for tool_call in tool_calls:
                function = _field(tool_call, "function")
                tool_name = _field(function, "name") or ""
                arguments = _parse_arguments(_field(function, "arguments"))
                if tool_name == "run_sql":
                    result_text, _ = _execute_run_sql(arguments, recorder, settings)
                elif tool_name == "generate_chart":
                    result_text = _execute_generate_chart(arguments, recorder, settings)
                else:
                    error = (
                        f"Unknown tool: {tool_name!r}. Only run_sql and generate_chart "
                        "are available."
                    )
                    recorder.add(
                        kind="tool",
                        tool_name=tool_name,
                        sql_status=None,
                        error=error,
                        duration_ms=0,
                    )
                    result_text = json.dumps(
                        {"ok": False, "error_type": "unknown_tool", "message": error},
                        ensure_ascii=False,
                    )
                tool_message = {
                    "role": "tool",
                    "content": result_text,
                    "tool_name": tool_name,
                }
                messages.append(tool_message)
                trace_messages.append({**tool_message, "tool_calls": []})

        # Tool budget exhausted: force one final answer without tools.
        final_instruction = {"role": "user", "content": _FINAL_INSTRUCTION}
        messages.append(final_instruction)
        trace_messages.append({**final_instruction, "tool_calls": []})
        response = call_model(allow_tools=False)
        trace_messages.append(_serialize_assistant_message(response.message))
        content = (_field(response.message, "content") or "").strip()
        if not content:
            raise LLMClientError("Model returned an empty final answer")
        return AgentResult(
            answer=_attach_chart_markdown(content, charts),
            status="ok",
            error=None,
            sql_calls=sql_calls,
            charts=charts,
            steps=recorder.steps,
            trace_messages=trace_messages,
            llm_calls=llm_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
    except Exception as exc:
        error = _short_error(str(exc)) or type(exc).__name__
        return AgentResult(
            answer=None,
            status="error",
            error=error,
            sql_calls=sql_calls,
            charts=charts,
            steps=recorder.steps,
            trace_messages=trace_messages,
            llm_calls=llm_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
