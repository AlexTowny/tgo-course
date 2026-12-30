"""Unit tests for deterministic chart tool-call evaluation metrics."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pytest

EVAL_ROOT = Path(__file__).resolve().parents[1]
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from chart_metrics import (  # noqa: E402
    CHECK_KEYS,
    compute_chart_metrics,
    extract_chart_tool_calls,
    load_chart_questions,
    match_chart_calls,
    normalize_axis_value,
    rows_match,
)


def month_spec() -> dict:
    return {
        "x_kind": "month",
        "require_hue": False,
        "allow_swap": False,
    }


def hue_spec() -> dict:
    return {
        "x_kind": "month",
        "require_hue": True,
        "allow_swap": False,
    }


def test_chart_question_set_has_ten_unique_questions() -> None:
    questions = load_chart_questions(EVAL_ROOT / "chart_questions.jsonl")
    assert len(questions) == 10
    assert [item["id"] for item in questions] == [f"C{i:02d}" for i in range(1, 11)]
    assert len({item["id"] for item in questions}) == 10
    types = [item["chart_type"] for item in questions]
    assert types.count("bar") == 5
    assert types.count("line") == 4
    assert types.count("scatter") == 1
    assert sum(bool(item["require_hue"]) for item in questions) == 1
    assert sum(bool(item["allow_swap"]) for item in questions) == 1
    assert all(item["expected_rows"] > 0 for item in questions)
    groups = {item["group"] for item in questions}
    assert groups == {
        "events_trends",
        "events_scatter",
        "events_comparison",
        "events_ranking",
        "prices",
        "categories",
    }


def test_load_chart_questions_rejects_duplicate_ids(tmp_path: Path) -> None:
    line = (
        '{"id":"C01","group":"g","question":"q","chart_type":"bar",'
        '"expected_rows":1,"x_kind":"raw","require_hue":false,'
        '"allow_swap":false,"reference_sql":"SELECT 1 AS x, 1 AS y"}'
    )
    path = tmp_path / "bad.jsonl"
    path.write_text(line + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_chart_questions(path)


def test_normalize_axis_value_supports_temporal_forms() -> None:
    timestamp = dt.datetime(2015, 6, 1, tzinfo=dt.timezone.utc)
    assert normalize_axis_value(timestamp, "month") == "2015-06"
    assert normalize_axis_value(dt.date(2015, 6, 1), "month") == "2015-06"
    assert normalize_axis_value(6, "month") == "2015-06"
    assert normalize_axis_value(6.0, "month") == "2015-06"
    assert normalize_axis_value("June", "month") == "2015-06"
    assert normalize_axis_value("2015-06-01T00:00:00+00:00", "month") == "2015-06"
    assert normalize_axis_value("2015-06-01T00:00:00+00:00", "day") == "2015-06-01"
    assert normalize_axis_value(timestamp, "day") == "2015-06-01"


def test_rows_match_accepts_reordered_and_aliased_monthly_data() -> None:
    reference = [
        (dt.datetime(2015, 6, 1, tzinfo=dt.timezone.utc), 5043),
        (dt.datetime(2015, 7, 1, tzinfo=dt.timezone.utc), 5802),
    ]
    chart = {"chart_type": "bar", "x": "month", "y": "purchases", "hue": None}
    matched, reason = rows_match(
        reference,
        [("2015-07-01T00:00:00+00:00", 5802.0), (6, 5043.0)],
        ["month", "purchases"],
        chart,
        month_spec(),
    )
    assert matched is True
    assert reason is None


def test_rows_match_rejects_wrong_values_and_missing_axis_column() -> None:
    reference = [(dt.datetime(2015, 6, 1, tzinfo=dt.timezone.utc), 5043)]
    chart = {"chart_type": "bar", "x": "month", "y": "purchases", "hue": None}
    matched, reason = rows_match(
        reference,
        [("2015-06-01", 9999)],
        ["month", "purchases"],
        chart,
        month_spec(),
    )
    assert matched is False
    assert "does not match" in (reason or "")
    matched, reason = rows_match(
        reference,
        [("2015-06-01", 5043)],
        ["other", "purchases"],
        chart,
        month_spec(),
    )
    assert matched is False
    assert "missing" in (reason or "")


def test_rows_match_allows_swapped_axes_only_for_scatter() -> None:
    reference = [(100, 10), (200, 20)]
    chart = {"chart_type": "scatter", "x": "purchases", "y": "views", "hue": None}
    allowed = {"x_kind": "raw", "require_hue": False, "allow_swap": True}
    denied = {"x_kind": "raw", "require_hue": False, "allow_swap": False}
    matched, _ = rows_match(
        reference,
        [(10, 100), (20, 200)],
        ["purchases", "views"],
        chart,
        allowed,
    )
    assert matched is True
    matched, _ = rows_match(
        reference,
        [(10, 100), (20, 200)],
        ["purchases", "views"],
        chart,
        denied,
    )
    assert matched is False


def test_rows_match_checks_hue_and_reference_column_order() -> None:
    reference = [
        (dt.datetime(2015, 6, 1, tzinfo=dt.timezone.utc), "view", 100),
        (dt.datetime(2015, 6, 1, tzinfo=dt.timezone.utc), "transaction", 10),
    ]
    chart = {
        "chart_type": "bar",
        "x": "month",
        "y": "events",
        "hue": "event_type",
    }
    matched, reason = rows_match(
        reference,
        [("June", "transaction", 10.0), ("2015-06-01", "view", 100.0)],
        ["month", "event_type", "events"],
        chart,
        hue_spec(),
    )
    assert matched is True
    assert reason is None

    matched, reason = rows_match(
        reference,
        [("June", 10.0), ("2015-06-01", 100.0)],
        ["month", "events"],
        chart,
        hue_spec(),
    )
    assert matched is False
    assert "missing" in (reason or "")


def test_extract_chart_tool_calls_and_match_chart_calls() -> None:
    payload = {
        "trace": {
            "messages": [
                {"role": "user", "content": "plot", "tool_calls": []},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"name": "run_sql", "arguments": {"query": "SELECT 1"}},
                        {
                            "name": "generate_chart",
                            "arguments": {
                                "query": "SELECT 1 AS x, 2 AS y",
                                "chart_type": "bar",
                                "x": "x",
                                "y": "y",
                            },
                        },
                        {
                            "name": "generate_chart",
                            "arguments": '{"query":"SELECT 2 AS a, 3 AS b",'
                            '"chart_type":"line","x":"a","y":"b","title":"T"}',
                        },
                    ],
                },
            ]
        }
    }
    calls = extract_chart_tool_calls(payload)
    assert len(calls) == 2
    assert calls[0]["parse_ok"] is True
    assert calls[0]["arguments"]["chart_type"] == "bar"
    assert calls[1]["arguments"]["title"] == "T"

    charts = [
        {"chart_type": "bar", "x": "x", "y": "y", "hue": None},
        {"chart_type": "line", "x": "a", "y": "b", "hue": None},
    ]
    pairs = match_chart_calls(charts, calls)
    assert len(pairs) == 2
    assert pairs[0][1]["query"] == "SELECT 1 AS x, 2 AS y"
    assert pairs[1][1]["query"] == "SELECT 2 AS a, 3 AS b"
    unmatched = match_chart_calls(
        [{"chart_type": "scatter", "x": "x", "y": "y", "hue": None}], calls
    )
    assert unmatched[0][1] is None


def make_chart_prediction(*, correct: bool, checks: dict | None = None, group: str = "events_trends", **overrides):
    base_checks = {key: True for key in CHECK_KEYS}
    if checks:
        base_checks.update(checks)
    record = {
        "id": "C01",
        "group": group,
        "correct": correct,
        "checks": base_checks,
        "latency_ms": 1000,
        "total_tokens": 100,
        "status": "ok",
        "chart_tool_calls": 1,
        "invalid_chart_tool_calls": 0,
    }
    record.update(overrides)
    return record


def test_compute_chart_metrics_aggregates_checks_and_groups() -> None:
    predictions = [
        make_chart_prediction(correct=True),
        make_chart_prediction(
            correct=False,
            group="prices",
            checks={"data_match": False, "png_ok": False},
            latency_ms=3000,
            total_tokens=300,
            chart_tool_calls=2,
            invalid_chart_tool_calls=1,
        ),
    ]
    metrics = compute_chart_metrics(predictions)
    assert metrics["total_questions"] == 2
    assert metrics["correct_charts"] == 1
    assert metrics["chart_accuracy"] == 0.5
    assert metrics["chart_generated_rate"] == 1.0
    assert metrics["data_match_rate"] == 0.5
    assert metrics["png_ok_rate"] == 0.5
    assert metrics["avg_chart_calls_per_question"] == 1.5
    assert metrics["total_chart_tool_calls"] == 3
    assert metrics["invalid_chart_tool_calls"] == 1
    assert metrics["avg_latency_ms"] == 2000.0
    assert metrics["p95_latency_ms"] == 3000.0
    assert metrics["group_accuracy"]["events_trends"]["accuracy"] == 1.0
    assert metrics["group_accuracy"]["prices"]["accuracy"] == 0.0


def test_compute_chart_metrics_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        compute_chart_metrics([])
