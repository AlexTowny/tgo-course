"""Deterministic answer normalisation and evaluation metrics.

The two primary metrics are:

* ``valid_query_rate = valid SQL tool calls / all SQL tool calls``
* ``accuracy = correct final answers / all questions``

SQL correctness is deliberately not required for answer accuracy: the answer
must match the reference, while SQL validity is tracked separately.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from typing import Any

_SPACE_AROUND = " \t\r\n.!\"'`"
_NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def normalize_answer(value: Any) -> str:
    """Normalise a final answer for exact comparison.

    Lowercases text, strips surrounding whitespace/punctuation, removes common
    thousands separators from integers, and turns ``123.0`` into ``123``. Text
    answers are not otherwise rewritten.
    """
    if value is None:
        return ""
    text = str(value).strip().lower().strip(_SPACE_AROUND)
    if text in {"yes", "no", "unknown"}:
        return text
    candidate = text.replace(",", "").replace("_", "").replace(" ", "")
    if not _NUMBER_RE.fullmatch(candidate):
        return text
    try:
        number = Decimal(candidate)
    except InvalidOperation:
        return text
    if number == number.to_integral_value():
        return str(int(number))
    return format(number.normalize(), "f")


def answers_match(predicted: Any, expected: Any) -> bool:
    """Return True when the normalised predicted answer equals the reference."""
    return normalize_answer(predicted) == normalize_answer(expected)


def nearest_rank(values: list[float], percentile: float) -> float | None:
    """Return the nearest-rank percentile, or None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return float(ordered[rank - 1])


def compute_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate prediction records into primary and diagnostic metrics."""
    total = len(predictions)
    if total == 0:
        raise ValueError("At least one prediction is required")
    correct = sum(1 for item in predictions if item["correct"])
    latencies = [float(item.get("latency_ms") or 0) for item in predictions]

    sql_calls = [
        call
        for item in predictions
        for call in (item.get("sql_calls") or [])
    ]
    valid_sql = sum(1 for call in sql_calls if call.get("status") == "valid")
    rejected_sql = sum(1 for call in sql_calls if call.get("status") == "rejected")
    error_sql = sum(1 for call in sql_calls if call.get("status") == "error")
    total_sql = len(sql_calls)

    groups: dict[str, list[bool]] = defaultdict(list)
    for item in predictions:
        groups[item["group"]].append(bool(item["correct"]))

    failed_requests = sum(1 for item in predictions if item.get("status") != "ok")
    p95 = nearest_rank(latencies, 0.95)
    total_tokens = sum(int(item.get("total_tokens") or 0) for item in predictions)

    return {
        "total_questions": total,
        "correct_answers": correct,
        "accuracy": round(correct / total, 4),
        "total_sql_calls": total_sql,
        "valid_sql_calls": valid_sql,
        "rejected_sql_calls": rejected_sql,
        "error_sql_calls": error_sql,
        "valid_query_rate": round(valid_sql / total_sql, 4) if total_sql else None,
        "service_failure_rate": round(failed_requests / total, 4),
        "avg_sql_calls_per_question": round(total_sql / total, 2),
        "avg_latency_ms": round(sum(latencies) / total, 1),
        "p95_latency_ms": round(p95, 1) if p95 is not None else None,
        "total_tokens": total_tokens,
        "avg_total_tokens": round(total_tokens / total, 1),
        "group_accuracy": {
            group: {"correct": sum(values), "total": len(values), "accuracy": round(sum(values) / len(values), 4)}
            for group, values in sorted(groups.items())
        },
        "questions_without_sql": sum(1 for item in predictions if not item.get("sql_calls")),
        "generated_at": None,
    }
