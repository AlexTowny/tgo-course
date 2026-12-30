"""Database access helpers for analytics queries and append-only service logs."""

from __future__ import annotations

import datetime as dt
import decimal
import json
import uuid
from collections.abc import Iterable, Sequence
from typing import Any

import psycopg

from .config import Settings

# A conservative cap on how many rows are serialized into the LLM context.
_MAX_SERIALIZED_ROWS = 50


def jsonable(value: Any) -> Any:
    """Convert common PostgreSQL values into JSON-serializable Python objects."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, decimal.Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    return str(value)


def _set_utc_and_timeout(cur: psycopg.Cursor[Any], timeout_ms: int) -> None:
    cur.execute("SELECT set_config('statement_timeout', %s, false)", (str(timeout_ms),))
    cur.execute("SELECT set_config('TimeZone', 'UTC', false)")
    cur.execute("SELECT set_config('search_path', 'analytics, pg_catalog', false)")


def run_readonly_select(
    normalized_sql: str,
    settings: Settings,
) -> tuple[list[str], list[dict[str, Any]], bool]:
    """Execute a guardrail-approved SELECT under the read-only role.

    Returns column names, rows as dictionaries, and a truncated flag. The outer
    LIMIT is added in the database, so a large result is never fetched in full.
    """
    limit = settings.sql_row_limit
    wrapped = f"SELECT * FROM ({normalized_sql}) AS _agent_query LIMIT {limit + 1}"
    with psycopg.connect(settings.readonly_dsn, connect_timeout=10) as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            _set_utc_and_timeout(cur, settings.sql_statement_timeout_ms)
            cur.execute(wrapped)
            if cur.description is None:
                return [], [], False
            columns = [column.name for column in cur.description]
            raw_rows = cur.fetchmany(limit + 1)
    truncated = len(raw_rows) > limit
    rows = [
        {column: jsonable(value) for column, value in zip(columns, row, strict=True)}
        for row in raw_rows[:limit]
    ]
    return columns, rows, truncated


def serialize_tool_result(
    columns: list[str],
    rows: list[dict[str, Any]],
    truncated: bool,
    max_chars: int,
) -> str:
    """Serialize a query result for the model, shrinking rows to fit the budget."""
    included_rows = list(rows)
    extra_truncated = False
    while True:
        is_truncated = truncated or extra_truncated
        payload = {
            "ok": True,
            "columns": columns,
            "rows": included_rows,
            "row_count": len(rows),
            "truncated": is_truncated,
        }
        if is_truncated:
            payload["warning"] = (
                "Result is incomplete: only a preview of rows is shown. Do not answer "
                "from this row count. Rewrite the query with aggregation (for example "
                "a subquery with COUNT(*)) or a tighter filter."
            )
        text = json.dumps(payload, ensure_ascii=False, default=str)
        if len(text) <= max_chars or len(included_rows) <= 1:
            return text
        included_rows = included_rows[: max(1, len(included_rows) // 2)]
        extra_truncated = True
        if len(included_rows) > _MAX_SERIALIZED_ROWS:
            included_rows = included_rows[:_MAX_SERIALIZED_ROWS]


def healthcheck_analytics(settings: Settings) -> None:
    """Check that the read-only role can query analytics."""
    with psycopg.connect(settings.readonly_dsn, connect_timeout=5) as conn:
        with conn.cursor() as cur:
            cur.execute("SET statement_timeout = '3000ms'")
            cur.execute("SELECT 1 FROM analytics.events LIMIT 1")


def healthcheck_logs(settings: Settings) -> None:
    """Check that the writer role can read the log table."""
    with psycopg.connect(settings.writer_dsn, connect_timeout=5) as conn:
        with conn.cursor() as cur:
            cur.execute("SET statement_timeout = '3000ms'")
            cur.execute("SELECT 1 FROM service.query_logs LIMIT 1")


def insert_request_log(
    settings: Settings,
    *,
    log: dict[str, Any],
    steps: Sequence[dict[str, Any]],
) -> None:
    """Insert one request record and all of its agent steps atomically."""
    log_sql = """
        INSERT INTO service.query_logs (
            request_id, created_at, question, answer, status, profile, prompt_version,
            model, client, latency_ms, prompt_tokens, completion_tokens, total_tokens,
            llm_calls, sql_calls, valid_sql_calls, rejected_sql_calls, error
        ) VALUES (
            %(request_id)s, %(created_at)s, %(question)s, %(answer)s, %(status)s,
            %(profile)s, %(prompt_version)s, %(model)s, %(client)s, %(latency_ms)s,
            %(prompt_tokens)s, %(completion_tokens)s, %(total_tokens)s,
            %(llm_calls)s, %(sql_calls)s, %(valid_sql_calls)s, %(rejected_sql_calls)s,
            %(error)s
        )
    """
    step_sql = """
        INSERT INTO service.agent_steps (
            request_id, step_no, kind, tool_name, sql_text, sql_status, error,
            duration_ms, prompt_tokens, completion_tokens
        ) VALUES (
            %(request_id)s, %(step_no)s, %(kind)s, %(tool_name)s, %(sql_text)s,
            %(sql_status)s, %(error)s, %(duration_ms)s, %(prompt_tokens)s,
            %(completion_tokens)s
        )
    """
    with psycopg.connect(settings.writer_dsn, connect_timeout=10) as conn:
        with conn.cursor() as cur:
            cur.execute(log_sql, log)
            if steps:
                cur.executemany(step_sql, list(steps))


_WINDOW_HOURS: dict[str, int | None] = {
    "1h": 1,
    "24h": 24,
    "7d": 168,
    "30d": 720,
    "all": None,
}


def parse_window(window: str) -> int | None:
    """Map a human-readable window name to hours, or ``None`` for all time."""
    if window not in _WINDOW_HOURS:
        raise ValueError(f"Unsupported window: {window}")
    return _WINDOW_HOURS[window]


def _nearest_rank(values: Iterable[float], percentile: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    import math

    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def fetch_metrics(
    settings: Settings,
    *,
    window: str = "24h",
    include_eval: bool = False,
) -> dict[str, Any]:
    """Compute service metrics from append-only request logs."""
    hours = parse_window(window)
    conditions: list[str] = []
    params: list[Any] = []
    if hours is not None:
        cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours)
        conditions.append("created_at >= %s")
        params.append(cutoff)
    if not include_eval:
        conditions.append("client <> 'eval'")
    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"""
        SELECT status, latency_ms, prompt_tokens, completion_tokens, total_tokens,
               llm_calls, sql_calls, valid_sql_calls, rejected_sql_calls
        FROM service.query_logs
        {where}
    """
    with psycopg.connect(settings.writer_dsn, connect_timeout=10) as conn:
        with conn.cursor() as cur:
            cur.execute("SET TIME ZONE 'UTC'")
            cur.execute(sql, params)
            rows = cur.fetchall()

    total = len(rows)
    latencies = [row[1] for row in rows]
    failed = sum(1 for row in rows if row[0] != "ok")
    sql_total = sum(row[6] for row in rows)
    sql_valid = sum(row[7] for row in rows)
    p95 = _nearest_rank(latencies, 0.95)
    return {
        "window": window,
        "include_eval": include_eval,
        "total_requests": total,
        "successful_requests": total - failed,
        "failed_requests": failed,
        "success_rate": round((total - failed) / total, 4) if total else None,
        "failure_rate": round(failed / total, 4) if total else None,
        "avg_latency_ms": round(sum(latencies) / total, 1) if total else None,
        "p95_latency_ms": round(p95, 1) if p95 is not None else None,
        "total_tokens": sum(row[4] for row in rows),
        "prompt_tokens": sum(row[2] for row in rows),
        "completion_tokens": sum(row[3] for row in rows),
        "total_sql_calls": sql_total,
        "valid_sql_calls": sql_valid,
        "invalid_sql_calls": sql_total - sql_valid,
        "valid_query_rate": round(sql_valid / sql_total, 4) if sql_total else None,
        "guardrail_rejections": sum(row[8] for row in rows),
        "avg_llm_calls": round(sum(row[5] for row in rows) / total, 2) if total else None,
        "avg_sql_calls": round(sql_total / total, 2) if total else None,
    }
