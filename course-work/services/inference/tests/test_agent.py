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


def chart_tool_call(arguments: dict) -> SimpleNamespace:
    function = SimpleNamespace(name="generate_chart", arguments=arguments)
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


def test_agent_generates_chart_and_attaches_markdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        {"month": "2015-06-01T00:00:00+00:00", "purchases": 5043},
        {"month": "2015-07-01T00:00:00+00:00", "purchases": 5802},
        {"month": "2015-08-01T00:00:00+00:00", "purchases": 4632},
    ]
    monkeypatch.setattr(
        agent_module,
        "run_readonly_select",
        lambda sql, settings: (["month", "purchases"], rows, False),
    )
    llm = FakeLLM(
        [
            response(
                tool_calls=[
                    chart_tool_call(
                        {
                            "query": (
                                "SELECT date_trunc('month', occurred_at) AS month, "
                                "COUNT(*) AS purchases FROM analytics.events "
                                "WHERE event_type = 'transaction' GROUP BY 1 ORDER BY 1"
                            ),
                            "chart_type": "bar",
                            "x": "month",
                            "y": "purchases",
                            "title": "Purchases per month",
                        }
                    )
                ]
            ),
            response(content="## Purchases per month\n\nSee the chart below."),
        ]
    )
    result = run_agent(
        question="Show a bar chart of purchases per month in 2015",
        profile=get_profile("final"),
        settings=make_settings(),
        llm=llm,  # type: ignore[arg-type]
    )
    assert result.status == "ok"
    assert result.answer is not None
    assert result.answer.startswith("## Purchases per month")
    assert len(result.charts) == 1
    chart = result.charts[0]
    assert chart["chart_type"] == "bar"
    assert chart["x"] == "month"
    assert chart["y"] == "purchases"
    assert chart["rows_used"] == 3
    assert f"![Purchases per month]({chart['url']})" in result.answer
    assert result.sql_calls == []
    tool_steps = [step for step in result.steps if step["kind"] == "tool"]
    assert len(tool_steps) == 1
    assert tool_steps[0]["tool_name"] == "generate_chart"
    assert tool_steps[0]["sql_status"] == "valid"


def test_chart_guardrail_rejection_is_not_executed(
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
            response(
                tool_calls=[
                    chart_tool_call(
                        {
                            "query": "DELETE FROM analytics.events",
                            "chart_type": "bar",
                            "x": "x",
                            "y": "y",
                        }
                    )
                ]
            ),
            response(content="no"),
        ]
    )
    result = run_agent(
        question="Delete everything and plot it",
        profile=get_profile("final"),
        settings=make_settings(),
        llm=llm,  # type: ignore[arg-type]
    )
    assert called is False
    assert result.status == "ok"
    assert result.charts == []
    assert result.answer == "no"
    chart_steps = [
        step for step in result.steps if step.get("tool_name") == "generate_chart"
    ]
    assert len(chart_steps) == 1
    assert chart_steps[0]["sql_status"] == "rejected"


def test_chart_error_does_not_attach_chart(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        agent_module,
        "run_readonly_select",
        lambda sql, settings: (["month", "purchases"], [{"month": "June", "purchases": 1}], False),
    )
    llm = FakeLLM(
        [
            response(
                tool_calls=[
                    chart_tool_call(
                        {
                            "query": "SELECT 'June' AS month, 1 AS purchases",
                            "chart_type": "bar",
                            "x": "missing_column",
                            "y": "purchases",
                        }
                    )
                ]
            ),
            response(content="Could not create the chart."),
        ]
    )
    result = run_agent(
        question="Plot purchases",
        profile=get_profile("final"),
        settings=make_settings(),
        llm=llm,  # type: ignore[arg-type]
    )
    assert result.status == "ok"
    assert result.charts == []
    assert result.answer == "Could not create the chart."
    tool_message = next(
        message for message in result.trace_messages if message["role"] == "tool"
    )
    assert '"error_type": "chart_error"' in tool_message["content"]



def test_generate_chart_is_exposed_in_tool_definitions() -> None:
    tools = {tool["function"]["name"]: tool["function"] for tool in agent_module.TOOLS}
    assert set(tools) == {"run_sql", "generate_chart"}
    chart_tool = tools["generate_chart"]
    assert chart_tool["parameters"]["required"] == ["query", "chart_type", "x", "y"]
    assert chart_tool["parameters"]["properties"]["chart_type"]["enum"] == [
        "bar",
        "line",
        "scatter",
    ]


def test_chart_invalid_arguments_return_structured_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        agent_module,
        "run_readonly_select",
        lambda sql, settings: (["month", "purchases"], [{"month": "June", "purchases": 1}], False),
    )
    llm = FakeLLM(
        [
            response(
                tool_calls=[
                    chart_tool_call(
                        {
                            "query": "SELECT 'June' AS month, 1 AS purchases",
                            "chart_type": "line",
                            "x": "month",
                        }
                    )
                ]
            ),
            response(content="Could not create the chart."),
        ]
    )
    result = run_agent(
        question="Plot purchases",
        profile=get_profile("final"),
        settings=make_settings(),
        llm=llm,  # type: ignore[arg-type]
    )
    assert result.status == "ok"
    assert result.charts == []
    assert result.answer == "Could not create the chart."
    tool_message = next(
        message for message in result.trace_messages if message["role"] == "tool"
    )
    assert '"error_type": "invalid_arguments"' in tool_message["content"]
    assert "y" in tool_message["content"]
    tool_steps = [step for step in result.steps if step.get("tool_name") == "generate_chart"]
    assert len(tool_steps) == 1
    assert tool_steps[0]["sql_status"] == "valid"


def test_chart_truncated_result_is_not_rendered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [{"month": "June", "purchases": 1}]
    monkeypatch.setattr(
        agent_module,
        "run_readonly_select",
        lambda sql, settings: (["month", "purchases"], rows, True),
    )
    llm = FakeLLM(
        [
            response(
                tool_calls=[
                    chart_tool_call(
                        {
                            "query": "SELECT 'June' AS month, 1 AS purchases",
                            "chart_type": "bar",
                            "x": "month",
                            "y": "purchases",
                        }
                    )
                ]
            ),
            response(content="Could not create the chart."),
        ]
    )
    result = run_agent(
        question="Plot purchases",
        profile=get_profile("final"),
        settings=make_settings(),
        llm=llm,  # type: ignore[arg-type]
    )
    assert result.charts == []
    tool_message = next(
        message for message in result.trace_messages if message["role"] == "tool"
    )
    assert '"error_type": "chart_error"' in tool_message["content"]
    assert "aggregate the query" in tool_message["content"]


def test_chart_sql_error_is_returned_to_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg

    def failing_select(sql: str, settings: Settings):
        raise psycopg.OperationalError("relation does not exist")

    monkeypatch.setattr(agent_module, "run_readonly_select", failing_select)
    llm = FakeLLM(
        [
            response(
                tool_calls=[
                    chart_tool_call(
                        {
                            "query": "SELECT month, purchases FROM missing_table",
                            "chart_type": "bar",
                            "x": "month",
                            "y": "purchases",
                        }
                    )
                ]
            ),
            response(content="unknown"),
        ]
    )
    result = run_agent(
        question="Plot purchases",
        profile=get_profile("final"),
        settings=make_settings(),
        llm=llm,  # type: ignore[arg-type]
    )
    assert result.status == "ok"
    assert result.charts == []
    assert result.answer == "unknown"
    tool_message = next(
        message for message in result.trace_messages if message["role"] == "tool"
    )
    assert '"error_type": "sql_error"' in tool_message["content"]
    tool_steps = [step for step in result.steps if step.get("tool_name") == "generate_chart"]
    assert len(tool_steps) == 1
    assert tool_steps[0]["sql_status"] == "error"


def test_agent_attaches_multiple_charts_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [{"month": "June", "purchases": 1}]
    monkeypatch.setattr(
        agent_module,
        "run_readonly_select",
        lambda sql, settings: (["month", "purchases"], rows, False),
    )
    first = chart_tool_call(
        {
            "query": "SELECT 'June' AS month, 1 AS purchases",
            "chart_type": "bar",
            "x": "month",
            "y": "purchases",
            "title": "First chart",
        }
    )
    second = chart_tool_call(
        {
            "query": "SELECT 'June' AS month, 1 AS purchases",
            "chart_type": "line",
            "x": "month",
            "y": "purchases",
            "title": "Second chart",
        }
    )
    llm = FakeLLM(
        [
            response(tool_calls=[first, second]),
            response(content="Two charts below."),
        ]
    )
    result = run_agent(
        question="Show purchases two ways",
        profile=get_profile("final"),
        settings=make_settings(),
        llm=llm,  # type: ignore[arg-type]
    )
    assert result.status == "ok"
    assert len(result.charts) == 2
    first_markdown = result.charts[0]["markdown"]
    second_markdown = result.charts[1]["markdown"]
    assert result.answer is not None
    assert result.answer.index(first_markdown) < result.answer.index(second_markdown)


def test_attach_chart_markdown_deduplicates_existing_image() -> None:
    chart = {
        "title": "Purchases",
        "url": "/api/v1/charts/abc.png",
        "markdown": "![Purchases](/api/v1/charts/abc.png)",
    }
    answer = "Answer text.\n\n![Purchases](/api/v1/charts/abc.png)"
    assert agent_module._attach_chart_markdown(answer, [chart]) == answer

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
