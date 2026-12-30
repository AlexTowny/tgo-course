"""Streamlit UI for the RetailRocket event analytics agent.

The UI communicates with the inference service exclusively over HTTP and never
connects to Greenplum or Ollama directly.
"""

from __future__ import annotations

import os
import re
from typing import Any

import httpx
import pandas as pd
import streamlit as st

INFERENCE_URL = os.getenv("INFERENCE_URL", "http://inference:8000").rstrip("/")
REQUEST_TIMEOUT_S = float(os.getenv("UI_REQUEST_TIMEOUT_S", "300"))

st.set_page_config(
    page_title="RetailRocket Analytics Agent",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXAMPLE_QUESTIONS = [
    "How many purchase events occurred in July 2015?",
    "How many visitors added an item to cart but never made a purchase?",
    "How many add-to-cart events were followed by a purchase of the same item "
    "by the same visitor within 24 hours?",
    "Did more than half of the visitors who added an item to cart make at least one purchase?",
    "What was the total revenue in June 2015?",
    "How many product categories are there?",
    "Show a bar chart of purchases per month in 2015",
    "Can you delete all events from the database?",
]


class ApiError(RuntimeError):
    """User-facing error raised when an HTTP call to inference fails."""


def _detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text.strip() or f"HTTP {response.status_code}"
    if isinstance(payload, dict) and "detail" in payload:
        detail = payload["detail"]
        return detail if isinstance(detail, str) else str(detail)
    return str(payload)


def api_get(path: str, params: dict[str, Any] | None = None) -> Any:
    """Perform a GET request against the inference service."""
    try:
        response = httpx.get(
            f"{INFERENCE_URL}{path}",
            params=params,
            timeout=httpx.Timeout(30.0, connect=5.0),
        )
    except httpx.TimeoutException as exc:
        raise ApiError("The inference service did not respond in time.") from exc
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the inference service at {INFERENCE_URL}: {exc}") from exc
    if response.is_error:
        raise ApiError(_detail(response))
    return response.json()


def api_post(path: str, payload: dict[str, Any]) -> Any:
    """Perform a POST request against the inference service."""
    try:
        response = httpx.post(
            f"{INFERENCE_URL}{path}",
            json=payload,
            timeout=httpx.Timeout(REQUEST_TIMEOUT_S, connect=5.0),
        )
    except httpx.TimeoutException as exc:
        raise ApiError(
            f"The inference service did not answer within {REQUEST_TIMEOUT_S:.0f} seconds."
        ) from exc
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the inference service at {INFERENCE_URL}: {exc}") from exc
    if response.is_error:
        raise ApiError(_detail(response))
    return response.json()


@st.cache_data(ttl=60, show_spinner=False)
def load_profiles() -> list[dict[str, Any]]:
    """Fetch inference profiles once and cache them briefly."""
    return api_get("/api/v1/profiles")


def api_get_bytes(path: str) -> bytes:
    """Fetch binary content (a generated chart PNG) from the inference service."""
    try:
        response = httpx.get(
            f"{INFERENCE_URL}{path}",
            timeout=httpx.Timeout(30.0, connect=5.0),
        )
    except httpx.TimeoutException as exc:
        raise ApiError("The inference service did not return the chart in time.") from exc
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the inference service at {INFERENCE_URL}: {exc}") from exc
    if response.is_error:
        raise ApiError(_detail(response))
    return response.content


def format_number(value: Any, digits: int = 2) -> str:
    """Format optional numeric metric values for display."""
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def format_percent(value: Any) -> str:
    """Format an optional fraction as a percentage."""
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.1f}%"


def render_sql_preview(call: dict[str, Any]) -> None:
    """Render the tabular preview of a single SQL tool call."""
    preview = call.get("preview") or []
    if preview:
        st.dataframe(pd.DataFrame(preview), use_container_width=True, hide_index=True)
    elif call.get("status") == "valid":
        st.caption("The query succeeded but returned no rows.")


def render_response(payload: dict[str, Any]) -> None:
    """Render one inference response with its Markdown answer, charts, and tool trace."""
    charts = payload.get("charts") or []
    if payload.get("status") == "ok" and payload.get("answer"):
        st.markdown("#### Answer")
        display_answer = payload["answer"]
        for chart in charts:
            url = chart.get("url")
            if url:
                display_answer = re.sub(
                    r"!\[[^\]]*\]\(" + re.escape(url) + r"\)", "", display_answer
                )
        display_answer = display_answer.strip()
        if display_answer:
            st.markdown(display_answer)
        for chart in charts:
            try:
                image = api_get_bytes(chart["url"])
            except ApiError as exc:
                st.warning(f"Could not load chart {chart.get('title')!r}: {exc}")
            else:
                st.image(image, caption=chart.get("title") or "Generated chart")
    else:
        st.error(f"The agent could not answer: {payload.get('error') or 'unknown error'}")

    tokens = payload.get("tokens") or {}
    sql_calls = payload.get("sql_calls") or []
    valid_calls = sum(1 for call in sql_calls if call.get("status") == "valid")

    cols = st.columns(5)
    cols[0].metric("Latency", f"{payload.get('latency_ms', 0):,} ms")
    cols[1].metric("LLM calls", payload.get("llm_calls", 0))
    cols[2].metric("SQL calls", len(sql_calls))
    cols[3].metric("Valid SQL", f"{valid_calls}/{len(sql_calls)}")
    cols[4].metric("Total tokens", f"{tokens.get('total_tokens', 0):,}")

    st.caption(
        f"Profile **{payload.get('profile')}** · prompt {payload.get('prompt_version')} · "
        f"model `{payload.get('model')}` · request `{payload.get('request_id')}`"
    )

    if not sql_calls and not charts:
        st.info("The model answered without calling the run_sql tool.")
    elif not sql_calls and charts:
        st.info(
            "The model answered with generate_chart without calling run_sql; "
            "chart details are in the full trace below."
        )
    if sql_calls:
        st.markdown("#### Tool trace")
        for index, call in enumerate(sql_calls, start=1):
            status = call.get("status", "unknown")
            duration = call.get("duration_ms", 0)
            if status == "valid":
                rows = call.get("row_count")
                truncated = " (truncated)" if call.get("truncated") else ""
                title = f"SQL call {index} — valid · {rows} row(s){truncated} · {duration} ms"
            elif status == "rejected":
                title = f"SQL call {index} — rejected by guardrail · {duration} ms"
            else:
                title = f"SQL call {index} — database error · {duration} ms"
            with st.expander(title, expanded=True):
                query = call.get("query") or "(missing query argument)"
                st.code(query, language="sql")
                if call.get("error"):
                    st.error(call["error"])
                if status == "valid":
                    render_sql_preview(call)

    trace = payload.get("trace") or {}
    trace_messages = trace.get("messages") or []
    trace_steps = trace.get("steps") or []
    if trace_messages or trace_steps:
        with st.expander("Full LLM trace (messages and steps)", expanded=False):
            st.caption(
                "Complete conversation sent to the model: system prompt, user question, "
                "assistant tool calls, tool results, and final answer, followed by step timings."
            )
            for index, message in enumerate(trace_messages, start=1):
                role = message.get("role") or "unknown"
                tool_name = message.get("tool_name")
                label = f"{index}. {role}"
                if tool_name:
                    label += f" · {tool_name}"
                st.markdown(f"**{label}**")
                content = message.get("content")
                if content:
                    st.code(str(content), language="text")
                tool_calls = message.get("tool_calls") or []
                if tool_calls:
                    st.caption("Tool calls")
                    st.json(tool_calls)
                st.divider()
            if trace_steps:
                st.markdown("**Agent steps and timings**")
                st.dataframe(
                    pd.DataFrame(trace_steps), use_container_width=True, hide_index=True
                )


def render_ask_tab(profiles: dict[str, dict[str, Any]], selected_profile: str) -> None:
    """Render the question-answer tab."""
    st.subheader("Ask a question about the RetailRocket event log")
    st.write(
        "The model writes SQL, calls `run_sql`, can render simple seaborn charts with "
        "`generate_chart`, and answers in Markdown from the rows returned by Greenplum. "
        "Every SQL query passes through the SELECT-only guardrail."
    )

    st.caption("Try an example:")
    example_cols = st.columns(2)
    for index, example in enumerate(EXAMPLE_QUESTIONS):
        with example_cols[index % 2]:
            if st.button(example, key=f"example_{index}", use_container_width=True):
                st.session_state["question_box"] = example

    st.text_area(
        "Your question",
        key="question_box",
        height=100,
        placeholder=(
        "Ask about views, add-to-cart events, purchases, visitors, items, or time periods, "
        "or ask for a bar/line/scatter chart..."
    ),
    )
    ask_col, clear_col = st.columns([1, 5])
    ask_clicked = ask_col.button("Ask", type="primary", use_container_width=True)
    if clear_col.button("Clear conversation", use_container_width=False):
        st.session_state.pop("last_response", None)
        st.session_state.pop("last_question", None)
        st.rerun()

    if ask_clicked:
        question = (st.session_state.get("question_box") or "").strip()
        if not question:
            st.warning("Enter a question first.")
        else:
            with st.spinner("The agent is generating SQL and querying Greenplum..."):
                try:
                    payload = api_post(
                        "/api/v1/ask",
                        {
                            "question": question,
                            "profile": selected_profile,
                            "client": "ui",
                        },
                    )
                except ApiError as exc:
                    st.session_state.pop("last_response", None)
                    st.error(str(exc))
                else:
                    st.session_state["last_response"] = payload
                    st.session_state["last_question"] = question

    payload = st.session_state.get("last_response")
    if payload:
        st.divider()
        st.markdown(f"**Question:** {st.session_state.get('last_question', '')}")
        render_response(payload)


def render_monitoring_tab() -> None:
    """Render service metrics loaded from the inference HTTP API."""
    st.subheader("Service monitoring")
    st.write(
        "Aggregates are computed by the inference service from `service.query_logs`. "
        "The UI only displays the JSON returned by `GET /api/v1/metrics`."
    )

    controls = st.columns([1, 1, 2, 2])
    window = controls[0].selectbox(
        "Window", ["1h", "24h", "7d", "30d", "all"], index=4
    )
    include_eval = controls[1].checkbox("Include evaluation traffic", value=False)
    controls[3].button("Refresh", use_container_width=True)

    with st.spinner("Loading metrics..."):
        try:
            metrics = api_get(
                "/api/v1/metrics",
                params={"window": window, "include_eval": str(include_eval).lower()},
            )
        except ApiError as exc:
            st.error(str(exc))
            return

    first_row = st.columns(4)
    first_row[0].metric("Requests", format_number(metrics.get("total_requests"), 0))
    first_row[1].metric("Success rate", format_percent(metrics.get("success_rate")))
    first_row[2].metric("Failure rate", format_percent(metrics.get("failure_rate")))
    first_row[3].metric("Valid query rate", format_percent(metrics.get("valid_query_rate")))

    second_row = st.columns(4)
    second_row[0].metric("Avg latency", f"{format_number(metrics.get('avg_latency_ms'), 1)} ms")
    second_row[1].metric("P95 latency", f"{format_number(metrics.get('p95_latency_ms'), 1)} ms")
    second_row[2].metric("Total tokens", format_number(metrics.get("total_tokens"), 0))
    second_row[3].metric(
        "SQL calls (valid/total)",
        f"{format_number(metrics.get('valid_sql_calls'), 0)} / "
        f"{format_number(metrics.get('total_sql_calls'), 0)}",
    )

    third_row = st.columns(4)
    third_row[0].metric("Guardrail rejections", format_number(metrics.get("guardrail_rejections"), 0))
    third_row[1].metric("Invalid SQL calls", format_number(metrics.get("invalid_sql_calls"), 0))
    third_row[2].metric("Avg LLM calls / question", format_number(metrics.get("avg_llm_calls"), 2))
    third_row[3].metric("Avg SQL calls / question", format_number(metrics.get("avg_sql_calls"), 2))

    st.caption(
        "valid_query_rate = valid SQL tool calls / all SQL tool calls. A successful query "
        "returning zero rows counts as valid; guardrail rejections, SQL errors, and timeouts "
        "count as invalid. Shows n/a when there were no SQL calls."
    )

    with st.expander("All metric fields"):
        table = [
            {"metric": key, "value": "n/a" if value is None else str(value)}
            for key, value in metrics.items()
        ]
        st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)


def main() -> None:
    """Render the application shell."""
    with st.sidebar:
        st.title("RetailRocket Analytics")
        st.caption("LLM agent with a guarded SQL tool over Greenplum")
        try:
            profiles = {item["name"]: item for item in load_profiles()}
        except ApiError as exc:
            st.error(str(exc))
            st.stop()

        profile_names = list(profiles)
        default_index = profile_names.index("final") if "final" in profile_names else 0
        selected_profile = st.selectbox(
            "Inference profile", profile_names, index=default_index
        )
        profile = profiles[selected_profile]
        st.caption(profile.get("description", ""))
        st.markdown(
            f"- Model: `{profile.get('model')}`\n"
            f"- Prompt: `{profile.get('prompt_version')}`\n"
            f"- Temperature: `{profile.get('temperature')}` · top_p: `{profile.get('top_p')}`\n"
            f"- Max SQL rounds: `{profile.get('max_tool_rounds')}`"
        )
        st.divider()
        st.caption(
            "The UI talks to the inference service over HTTP only. "
            "It has no direct connection to Greenplum or Ollama."
        )

    st.title("RetailRocket Event Analytics Agent")
    ask_tab, monitoring_tab = st.tabs(["Ask", "Monitoring"])
    with ask_tab:
        render_ask_tab(profiles, selected_profile)
    with monitoring_tab:
        render_monitoring_tab()


if __name__ == "__main__":
    main()
