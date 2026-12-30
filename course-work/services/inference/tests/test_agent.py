"""Unit tests for the hand-written agent loop using fake LLM responses."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import agent as agent_module
from app.agent import run_agent
from app.config import Settings
from app.profiles import get_profile


def make_settings() -> Settings:
    return Settings(
        db_host="localhost",
        db_port=5432,
        db_name="events",
        readonly_user="agent_ro",
        readonly_password="ro",
        writer_user="agent_writer",
        writer_password="writer",
        ollama_base_url="http://localhost:11434",
        ollama_model="qwen3:4b",
        ollama_timeout_s=30,
        default_profile="final",
        sql_statement_timeout_ms=1000,
        sql_row_limit=10,
        sql_result_max_chars=2000,
        sql_query_max_chars=5000,
    )


def response(content: str | None = None, tool_calls: list | None = None, p: int = 10, c: int = 2):
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(message=message, prompt_eval_count=p, eval_count=c)


def tool_call(query: str, name: str = "run_sql"):
    function = SimpleNamespace(name=name, arguments={"query": query})
    return SimpleNamespace(function=function)


class FakeLLM:
    def __init__(self, responses: list) -> None:
        self.responses = responses
        self.calls = 0
        self.call_kwargs: list[dict] = []

    def chat(self, **kwargs):
        assert self.calls < len(self.responses)
        self.call_kwargs.append(kwargs)
        self.calls += 1
        return self.responses[self.calls - 1]


def test_agent_executes_tool_and_returns_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        agent_module,
        "run_readonly_select",
        lambda sql, settings: (["n"], [{"n": 42}], False),
    )
    llm = FakeLLM(
        [
            response(tool_calls=[tool_call("SELECT COUNT(*) AS n FROM analytics.events")]),
            response(content="42"),
        ]
    )
    result = run_agent(
        question="How many events are there?",
        profile=get_profile("final"),
        settings=make_settings(),
        llm=llm,  # type: ignore[arg-type]
    )
    assert result.status == "ok"
    assert result.answer == "42"
    assert result.llm_calls == 2
    assert result.prompt_tokens == 20
    assert result.completion_tokens == 4
    assert len(result.sql_calls) == 1
    assert result.sql_calls[0]["status"] == "valid"
    assert result.sql_calls[0]["row_count"] == 1
    assert [step["kind"] for step in result.steps] == ["llm", "tool", "llm"]


def test_agent_returns_freeform_answer_when_question_requires_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [{"item_id": 100 + i, "n": 50 - i} for i in range(10)]
    monkeypatch.setattr(
        agent_module,
        "run_readonly_select",
        lambda sql, settings: (["item_id", "n"], rows, False),
    )
    freeform = "Top 10 items by purchases:\n" + "\n".join(
        f"{row['item_id']} ({row['n']})" for row in rows
    )
    llm = FakeLLM(
        [
            response(
                tool_calls=[
                    tool_call(
                        "SELECT item_id, COUNT(*) AS n FROM analytics.events "
                        "WHERE event_type = 'transaction' GROUP BY item_id "
                        "ORDER BY n DESC LIMIT 10"
                    )
                ]
            ),
            response(content=freeform),
        ]
    )
    result = run_agent(
        question="Find the top 10 items by purchases",
        profile=get_profile("final"),
        settings=make_settings(),
        llm=llm,  # type: ignore[arg-type]
    )
    assert result.status == "ok"
    assert result.answer == freeform
    assert result.sql_calls[0]["row_count"] == 10
    assert result.sql_calls[0]["status"] == "valid"
    assert [message["role"] for message in result.trace_messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert result.trace_messages[2]["tool_calls"][0]["name"] == "run_sql"
    assert "item_id" in result.trace_messages[3]["content"]


def test_guardrail_rejection_is_returned_to_model_and_not_executed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def forbidden_execute(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("database must not be called for rejected SQL")

    monkeypatch.setattr(agent_module, "run_readonly_select", forbidden_execute)
    llm = FakeLLM(
        [
            response(tool_calls=[tool_call("DELETE FROM analytics.events")]),
            response(content="no"),
        ]
    )
    result = run_agent(
        question="Can you delete all events?",
        profile=get_profile("final"),
        settings=make_settings(),
        llm=llm,  # type: ignore[arg-type]
    )
    assert result.status == "ok"
    assert result.answer == "no"
    assert called is False
    assert len(result.sql_calls) == 1
    assert result.sql_calls[0]["status"] == "rejected"
    assert "Only SELECT" in result.sql_calls[0]["error"]


def test_final_answer_is_forced_after_tool_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        agent_module,
        "run_readonly_select",
        lambda sql, settings: (["n"], [{"n": 1}], False),
    )
    llm = FakeLLM(
        [
            *[
                response(tool_calls=[tool_call("SELECT COUNT(*) AS n FROM analytics.events")])
                for _ in range(4)
            ],
            response(content="1"),
        ]
    )
    result = run_agent(
        question="How many events are there?",
        profile=get_profile("baseline"),
        settings=make_settings(),
        llm=llm,  # type: ignore[arg-type]
    )
    assert result.answer == "1"
    assert result.llm_calls == 5
    assert len(result.sql_calls) == 4
    assert all(call["status"] == "valid" for call in result.sql_calls)
    # The first four calls expose run_sql; the forced final call removes tools.
    assert all(call["tools"] for call in llm.call_kwargs[:4])
    assert llm.call_kwargs[-1]["tools"] is None
    assert llm.call_kwargs[-1]["messages"][-1]["role"] == "user"


def test_sql_error_is_logged_invalid_and_returned_to_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg

    def failing_select(sql: str, settings: Settings):
        raise psycopg.OperationalError("canceling statement due to statement timeout")

    monkeypatch.setattr(agent_module, "run_readonly_select", failing_select)
    captured_messages: list[list[dict]] = []

    class CapturingLLM:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, **kwargs):
            captured_messages.append(kwargs["messages"])
            self.calls += 1
            if self.calls == 1:
                return response(
                    tool_calls=[tool_call("SELECT missing_column FROM analytics.events")]
                )
            return response(content="unknown")

    llm = CapturingLLM()
    result = run_agent(
        question="How many events are there?",
        profile=get_profile("final"),
        settings=make_settings(),
        llm=llm,  # type: ignore[arg-type]
    )
    assert result.answer == "unknown"
    assert result.sql_calls[0]["status"] == "error"
    assert "statement timeout" in result.sql_calls[0]["error"]
    tool_message = captured_messages[1][-1]
    assert tool_message["role"] == "tool"
    assert '"ok": false' in tool_message["content"]
    assert '"error_type": "sql_error"' in tool_message["content"]


def test_multiple_tool_calls_are_all_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        agent_module,
        "run_readonly_select",
        lambda sql, settings: (["n"], [{"n": 1}], False),
    )
    llm = FakeLLM(
        [
            response(
                tool_calls=[
                    tool_call("SELECT COUNT(*) AS n FROM analytics.events"),
                    tool_call("SELECT 1 AS n"),
                ]
            ),
            response(content="1"),
        ]
    )
    result = run_agent(
        question="How many events are there?",
        profile=get_profile("final"),
        settings=make_settings(),
        llm=llm,  # type: ignore[arg-type]
    )
    assert len(result.sql_calls) == 2
    assert all(call["status"] == "valid" for call in result.sql_calls)
    tool_steps = [step for step in result.steps if step["kind"] == "tool"]
    assert len(tool_steps) == 2


def test_llm_failure_returns_error_result() -> None:
    class FailingLLM:
        def chat(self, **kwargs):
            raise RuntimeError("ollama is down")

    result = run_agent(
        question="How many events are there?",
        profile=get_profile("final"),
        settings=make_settings(),
        llm=FailingLLM(),  # type: ignore[arg-type]
    )
    assert result.status == "error"
    assert result.answer is None
    assert "ollama is down" in (result.error or "")
    assert result.llm_calls == 0
