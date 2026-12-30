"""Deterministic evaluation of chart tool calls.

Chart questions are scored from the ``generate_chart`` tool call in the agent
trace: the chart must be rendered, have the requested type and hue, plot the
same data as the question's reference SQL, return a valid PNG, and attach its
Markdown image to the final answer.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

CHART_TYPES = {"bar", "line", "scatter"}
X_KINDS = {"month", "day", "raw"}
REQUIRED_QUESTION_KEYS = (
    "id",
    "group",
    "question",
    "chart_type",
    "expected_rows",
    "x_kind",
    "require_hue",
    "allow_swap",
    "reference_sql",
)
CHECK_KEYS = (
    "status_ok",
    "tool_called",
    "chart_generated",
    "sql_valid",
    "chart_type_ok",
    "hue_ok",
    "rows_count_ok",
    "data_match",
    "png_ok",
    "markdown_ok",
)

_MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


def load_chart_questions(path: Path) -> list[dict[str, Any]]:
    """Load and validate the chart question set."""
    questions: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        for key in REQUIRED_QUESTION_KEYS:
            if key not in item:
                raise ValueError(f"{path}:{line_no} missing key {key!r}")
        if item["chart_type"] not in CHART_TYPES:
            raise ValueError(f"{path}:{line_no} unsupported chart_type {item['chart_type']!r}")
        if item["x_kind"] not in X_KINDS:
            raise ValueError(f"{path}:{line_no} unsupported x_kind {item['x_kind']!r}")
        if not isinstance(item["expected_rows"], int) or item["expected_rows"] <= 0:
            raise ValueError(f"{path}:{line_no} expected_rows must be a positive integer")
        if not isinstance(item["reference_sql"], str) or not item["reference_sql"].strip():
            raise ValueError(f"{path}:{line_no} reference_sql must be a non-empty string")
        questions.append(item)
    ids = [item["id"] for item in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chart question ids")
    return questions


def _parse_arguments(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def extract_chart_tool_calls(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract ``generate_chart`` calls from the response trace messages."""
    calls: list[dict[str, Any]] = []
    trace = payload.get("trace") or {}
    for message in trace.get("messages") or []:
        if message.get("role") != "assistant":
            continue
        for tool_call in message.get("tool_calls") or []:
            if tool_call.get("name") != "generate_chart":
                continue
            arguments = _parse_arguments(tool_call.get("arguments"))
            calls.append(
                {
                    "arguments": arguments,
                    "raw_arguments": tool_call.get("arguments"),
                    "parse_ok": isinstance(arguments, dict),
                }
            )
    return calls


def _normalize_number(value: Any) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None
    if not number.is_finite():
        return None
    if number == number.to_integral_value():
        return str(int(number))
    return format(number.normalize(), "f")


def normalize_axis_value(value: Any, kind: str) -> str:
    """Normalize an x-axis value, including monthly/daily time expressions."""
    if value is None:
        return ""
    if kind == "month":
        if isinstance(value, dt.datetime):
            return f"{value.year:04d}-{value.month:02d}"
        if isinstance(value, dt.date):
            return f"{value.year:04d}-{value.month:02d}"
        number = _normalize_number(value)
        if number is not None and "." not in number:
            month = int(number)
            if 1 <= month <= 12:
                return f"2015-{month:02d}"
        text = str(value).strip()
        iso_match = re.match(r"^(\d{4})-(\d{2})", text)
        if iso_match:
            return f"{iso_match.group(1)}-{iso_match.group(2)}"
        numeric_match = re.fullmatch(r"(\d{1,2})(?:\.0+)?", text)
        if numeric_match:
            month = int(numeric_match.group(1))
            if 1 <= month <= 12:
                return f"2015-{month:02d}"
        month_name = text.strip(" .").lower()
        if month_name in _MONTHS:
            return f"2015-{_MONTHS[month_name]:02d}"
        return text.lower()
    if kind == "day":
        if isinstance(value, dt.datetime):
            return value.date().isoformat()
        if isinstance(value, dt.date):
            return value.isoformat()
        text = str(value).strip()
        iso_match = re.match(r"^(\d{4}-\d{2}-\d{2})", text)
        if iso_match:
            return iso_match.group(1)
        return text.lower()
    return normalize_key(value)


def normalize_key(value: Any) -> str:
    """Normalize categorical/key values (hue, ids, event types)."""
    if value is None:
        return ""
    if isinstance(value, dt.datetime):
        return value.isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    number = _normalize_number(value)
    if number is not None:
        return number
    return str(value).strip().lower()


def normalize_y_value(value: Any) -> str | None:
    """Normalize a numeric y value into a canonical decimal string."""
    return _normalize_number(value)


def _match_chart_args(chart: dict[str, Any], arguments: dict[str, Any]) -> bool:
    def _clean(value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    if str(arguments.get("chart_type", "")).strip().lower() != str(
        chart.get("chart_type", "")
    ).strip().lower():
        return False
    if _clean(arguments.get("x")) != _clean(chart.get("x")):
        return False
    if _clean(arguments.get("y")) != _clean(chart.get("y")):
        return False
    return _clean(arguments.get("hue")) == _clean(chart.get("hue"))


def match_chart_calls(
    charts: list[dict[str, Any]], calls: list[dict[str, Any]]
) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Pair each rendered chart with the matching ``generate_chart`` call."""
    used: set[int] = set()
    pairs: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    for chart in charts:
        matched: dict[str, Any] | None = None
        for index, call in enumerate(calls):
            if index in used or not call.get("parse_ok"):
                continue
            arguments = call.get("arguments")
            if isinstance(arguments, dict) and _match_chart_args(chart, arguments):
                matched = arguments
                used.add(index)
                break
        pairs.append((chart, matched))
    return pairs


def canonicalize_rows(
    rows: list[Any],
    *,
    spec: dict[str, Any],
    chart: dict[str, Any] | None = None,
    columns: list[str] | None = None,
    reference: bool = False,
) -> list[tuple[str, ...]]:
    """Project rows into comparable (x, [hue], y) tuples."""
    require_hue = bool(spec.get("require_hue"))
    x_kind = spec["x_kind"]
    result: list[tuple[str, ...]] = []
    if reference:
        for row in rows:
            values = tuple(row)
            if require_hue:
                if len(values) < 3:
                    raise ValueError("reference row does not have x, hue, y")
                x, hue, y = values[0], values[1], values[2]
            else:
                if len(values) < 2:
                    raise ValueError("reference row does not have x, y")
                x, y = values[0], values[1]
                hue = None
            y_norm = normalize_y_value(y)
            if y_norm is None:
                raise ValueError("reference y is not numeric")
            if require_hue:
                result.append(
                    (normalize_axis_value(x, x_kind), normalize_key(hue), y_norm)
                )
            else:
                result.append((normalize_axis_value(x, x_kind), y_norm))
        return result

    if columns is None or chart is None:
        raise ValueError("candidate columns and chart metadata are required")
    column_index = {name: index for index, name in enumerate(columns)}
    for role in ("x", "y") + (("hue",) if require_hue else ()):
        name = chart.get(role)
        if not isinstance(name, str) or name not in column_index:
            raise ValueError(f"column {name!r} is missing from the SQL result")
    x_index = column_index[chart["x"]]
    y_index = column_index[chart["y"]]
    hue_index = column_index[chart["hue"]] if require_hue else None
    for row in rows:
        if isinstance(row, dict):
            getter = lambda key: row.get(key)  # noqa: E731
            x = getter(chart["x"])
            y = getter(chart["y"])
            hue = getter(chart["hue"]) if require_hue else None
        else:
            values = tuple(row)
            x = values[x_index]
            y = values[y_index]
            hue = values[hue_index] if require_hue and hue_index is not None else None
        y_norm = normalize_y_value(y)
        if y_norm is None:
            raise ValueError("candidate y is not numeric")
        if require_hue:
            result.append(
                (normalize_axis_value(x, x_kind), normalize_key(hue), y_norm)
            )
        else:
            result.append((normalize_axis_value(x, x_kind), y_norm))
    return result


def rows_match(
    reference_rows: list[tuple[Any, ...]],
    candidate_rows: list[Any],
    candidate_columns: list[str],
    chart: dict[str, Any],
    spec: dict[str, Any],
) -> tuple[bool, str | None]:
    """Compare candidate chart data against the reference SQL result."""
    try:
        reference = canonicalize_rows(reference_rows, spec=spec, reference=True)
        candidate = canonicalize_rows(
            candidate_rows,
            spec=spec,
            chart=chart,
            columns=candidate_columns,
        )
    except ValueError as exc:
        return False, str(exc)

    if spec.get("allow_swap") and not spec.get("require_hue"):
        swapped = [(y, x) for x, y in candidate]
        if Counter(swapped) == Counter(reference):
            return True, None
    if Counter(candidate) == Counter(reference):
        return True, None
    return False, "plotted data does not match the reference SQL result"


def compute_chart_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate chart-evaluation predictions into summary metrics."""
    total = len(predictions)
    if total == 0:
        raise ValueError("At least one prediction is required")
    correct = sum(1 for item in predictions if item.get("correct"))
    latencies = [float(item.get("latency_ms") or 0) for item in predictions]
    total_tokens = sum(int(item.get("total_tokens") or 0) for item in predictions)
    groups: dict[str, list[bool]] = defaultdict(list)
    for item in predictions:
        groups[item["group"]].append(bool(item.get("correct")))

    ordered = sorted(latencies)
    p95 = ordered[max(1, math.ceil(0.95 * len(ordered))) - 1]
    check_rates: dict[str, float] = {}
    for key in CHECK_KEYS:
        passed = sum(
            1
            for item in predictions
            if (item.get("checks") or {}).get(key)
        )
        check_rates[f"{key}_rate"] = round(passed / total, 4)

    chart_calls = sum(int(item.get("chart_tool_calls") or 0) for item in predictions)
    invalid_chart_calls = sum(
        int(item.get("invalid_chart_tool_calls") or 0) for item in predictions
    )
    return {
        "total_questions": total,
        "correct_charts": correct,
        "chart_accuracy": round(correct / total, 4),
        **check_rates,
        "service_failure_rate": round(
            sum(1 for item in predictions if item.get("status") != "ok") / total,
            4,
        ),
        "avg_chart_calls_per_question": round(chart_calls / total, 2),
        "total_chart_tool_calls": chart_calls,
        "invalid_chart_tool_calls": invalid_chart_calls,
        "avg_latency_ms": round(sum(latencies) / total, 1),
        "p95_latency_ms": round(p95, 1),
        "total_tokens": total_tokens,
        "avg_total_tokens": round(total_tokens / total, 1),
        "group_accuracy": {
            group: {
                "correct": sum(values),
                "total": len(values),
                "accuracy": round(sum(values) / len(values), 4),
            }
            for group, values in sorted(groups.items())
        },
        "generated_at": None,
    }
