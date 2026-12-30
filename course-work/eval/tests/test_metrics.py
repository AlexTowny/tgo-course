"""Unit tests for deterministic answer normalisation and evaluation metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

EVAL_ROOT = Path(__file__).resolve().parents[1]
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from metrics import answers_match, compute_metrics, normalize_answer  # noqa: E402
from run_eval import load_questions  # noqa: E402


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("42", "42"),
        ("  42  ", "42"),
        ("42.", "42"),
        ("42,000", "42000"),
        ("42000.0", "42000"),
        ("508,522,584.00", "508522584"),
        ("12.50", "12.5"),
        ("0.500", "0.5"),
        ("YES", "yes"),
        ("No!", "no"),
        ("Unknown", "unknown"),
        ("-7", "-7"),
        (None, ""),
    ],
)
def test_normalize_answer(raw: object, expected: str) -> None:
    assert normalize_answer(raw) == expected


def test_normalize_does_not_treat_number_as_substring() -> None:
    assert normalize_answer("For 42 days") == "for 42 days"


def test_answers_match_uses_only_normalized_text() -> None:
    assert answers_match(" 42000 ", "42000")
    assert answers_match("Yes.", "yes")
    assert not answers_match("unknown", "no")
    assert not answers_match("42.0", "43")


def make_prediction(
    *,
    correct: bool,
    group: str = "basic_counts",
    sql_calls: list[dict] | None = None,
    latency_ms: int = 1000,
    total_tokens: int = 100,
    status: str = "ok",
) -> dict:
    return {
        "id": "Q01",
        "group": group,
        "correct": correct,
        "sql_calls": sql_calls if sql_calls is not None else [{"status": "valid"}],
        "latency_ms": latency_ms,
        "total_tokens": total_tokens,
        "status": status,
    }


def test_valid_query_rate_counts_every_sql_call_including_retries() -> None:
    predictions = [
        make_prediction(
            correct=True,
            sql_calls=[{"status": "rejected"}, {"status": "error"}, {"status": "valid"}],
        ),
        make_prediction(
            correct=False,
            sql_calls=[{"status": "valid"}],
            group="comparisons",
        ),
    ]
    metrics = compute_metrics(predictions)
    assert metrics["total_sql_calls"] == 4
    assert metrics["valid_sql_calls"] == 2
    assert metrics["rejected_sql_calls"] == 1
    assert metrics["error_sql_calls"] == 1
    assert metrics["valid_query_rate"] == 0.5
    assert metrics["accuracy"] == 0.5
    assert metrics["service_failure_rate"] == 0.0
    assert metrics["group_accuracy"]["basic_counts"]["accuracy"] == 1.0
    assert metrics["group_accuracy"]["comparisons"]["accuracy"] == 0.0


def test_valid_zero_row_query_counts_as_valid() -> None:
    metrics = compute_metrics(
        [make_prediction(correct=True, sql_calls=[{"status": "valid", "row_count": 0}])]
    )
    assert metrics["valid_query_rate"] == 1.0


def test_valid_query_rate_is_none_without_sql_calls() -> None:
    metrics = compute_metrics(
        [
            make_prediction(correct=True, sql_calls=[], group="controls"),
            make_prediction(correct=True, sql_calls=[], group="controls"),
        ]
    )
    assert metrics["total_sql_calls"] == 0
    assert metrics["valid_query_rate"] is None
    assert metrics["questions_without_sql"] == 2
    assert metrics["accuracy"] == 1.0


def test_accuracy_does_not_require_valid_sql() -> None:
    metrics = compute_metrics(
        [make_prediction(correct=True, sql_calls=[{"status": "rejected"}], status="ok")]
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["valid_query_rate"] == 0.0


def test_compute_metrics_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        compute_metrics([])


def test_question_set_is_valid_and_balanced() -> None:
    questions = load_questions(EVAL_ROOT / "questions.jsonl")
    assert len(questions) == 44
    assert len({item["id"] for item in questions}) == 44
    answers = [item["expected"] for item in questions]
    assert answers.count("yes") == 6
    assert answers.count("no") == 6
    assert answers.count("unknown") == 2
    assert sum(item["answer_type"] == "integer" for item in questions) == 29
    assert sum(item["answer_type"] == "decimal" for item in questions) == 1
    groups = {item["group"] for item in questions}
    assert groups == {
        "basic_counts",
        "filters",
        "comparisons",
        "advanced",
        "controls",
        "item_properties",
    }
