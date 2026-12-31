"""Run the chart question set against the inference HTTP API and log to MLflow.

Unlike the numeric/question eval, chart answers are scored deterministically from
the ``generate_chart`` tool call: chart type, hue, rendered PNG, Markdown
attachment, and the plotted SQL result compared with each question's reference
SQL in Greenplum.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import psycopg

from chart_metrics import (
    CHECK_KEYS,
    compute_chart_metrics,
    extract_chart_tool_calls,
    load_chart_questions,
    match_chart_calls,
    rows_match,
)
from run_eval import DATASET_SHA256, fetch_profiles, file_sha256

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_QUESTIONS = EVAL_DIR / "chart_questions.jsonl"


def connect_db() -> psycopg.Connection:
    """Open a read-only connection to Greenplum for reference/candidate SQL."""
    dsn = psycopg.conninfo.make_conninfo(
        host=os.getenv("GP_HOST", "greenplum"),
        port=int(os.getenv("GP_PORT", "5432")),
        dbname=os.getenv("GP_DATABASE", "events"),
        user=os.getenv("GP_READONLY_USER", "agent_ro"),
        password=os.getenv("GP_READONLY_PASSWORD", "agent_ro_password"),
        connect_timeout=10,
        application_name="course-work-chart-eval",
    )
    conn = psycopg.connect(dsn, autocommit=True)
    with conn.cursor() as cur:
        cur.execute("SET TIME ZONE 'UTC'")
        cur.execute(
            "SET statement_timeout = "
            f"'{int(os.getenv('SQL_STATEMENT_TIMEOUT_MS', '10000'))}ms'"
        )
    return conn


def run_query(conn: psycopg.Connection, query: str) -> tuple[list[str], list[tuple[Any, ...]]]:
    """Execute one SELECT and return column names and tuple rows."""
    with conn.cursor() as cur:
        cur.execute(query)
        columns = [description.name for description in cur.description or []]
        rows = cur.fetchall()
    return columns, rows


def load_reference_results(
    conn: psycopg.Connection, questions: list[dict[str, Any]]
) -> dict[str, list[tuple[Any, ...]]]:
    """Execute all reference chart SQL queries once."""
    references: dict[str, list[tuple[Any, ...]]] = {}
    for item in questions:
        _, rows = run_query(conn, item["reference_sql"])
        if len(rows) != item["expected_rows"]:
            raise ValueError(
                f"{item['id']} reference SQL returned {len(rows)} rows, "
                f"expected {item['expected_rows']}"
            )
        references[item["id"]] = rows
    return references


def _base_checks(payload: dict[str, Any], calls: list[dict[str, Any]]) -> dict[str, bool]:
    steps = (payload.get("trace") or {}).get("steps") or []
    chart_steps = [
        step for step in steps if step.get("tool_name") == "generate_chart"
    ]
    sql_valid = any(
        step.get("sql_status") == "valid" and not step.get("error")
        for step in chart_steps
    )
    return {
        "status_ok": payload.get("status") == "ok",
        "tool_called": bool(calls),
        "chart_generated": False,
        "sql_valid": sql_valid,
        "chart_type_ok": False,
        "hue_ok": False,
        "rows_count_ok": False,
        "data_match": False,
        "png_ok": False,
        "markdown_ok": False,
    }


def evaluate_chart_candidate(
    *,
    spec: dict[str, Any],
    chart: dict[str, Any],
    call_arguments: dict[str, Any] | None,
    payload: dict[str, Any],
    reference_rows: list[tuple[Any, ...]],
    conn: psycopg.Connection,
    client: httpx.Client,
    base_url: str,
    base_checks: dict[str, bool],
) -> tuple[dict[str, bool], dict[str, Any]]:
    """Check one rendered chart and its matching tool call."""
    checks = dict(base_checks)
    checks["chart_generated"] = True
    checks["chart_type_ok"] = (
        str(chart.get("chart_type", "")).strip().lower()
        == str(spec["chart_type"]).strip().lower()
    )
    require_hue = bool(spec.get("require_hue"))
    checks["hue_ok"] = bool(chart.get("hue")) if require_hue else True
    checks["rows_count_ok"] = int(chart.get("rows_used") or 0) == int(
        spec["expected_rows"]
    )

    diagnostics: dict[str, Any] = {
        "chart": chart,
        "failure_reasons": [],
    }
    if call_arguments is None:
        diagnostics["failure_reasons"].append("no_matching_generate_chart_call")
    else:
        query = call_arguments.get("query")
        diagnostics["query"] = query
        if not isinstance(query, str) or not query.strip():
            diagnostics["failure_reasons"].append("generate_chart_missing_query")
        else:
            try:
                candidate_columns, candidate_rows = run_query(conn, query)
            except Exception as exc:  # noqa: BLE001 - DB/query failure is a failed chart
                diagnostics["failure_reasons"].append(
                    f"chart_sql_error: {type(exc).__name__}: {exc}"
                )
            else:
                matched, reason = rows_match(
                    reference_rows,
                    candidate_rows,
                    candidate_columns,
                    chart,
                    spec,
                )
                checks["data_match"] = matched
                if not matched and reason:
                    diagnostics["failure_reasons"].append(reason)

    url = chart.get("url")
    if isinstance(url, str) and url:
        try:
            response = client.get(f"{base_url}{url}")
        except httpx.HTTPError as exc:
            diagnostics["failure_reasons"].append(f"png_request_error: {exc}")
        else:
            content_type = response.headers.get("content-type", "")
            checks["png_ok"] = (
                response.status_code == 200
                and content_type.startswith("image/png")
                and response.content.startswith(b"\x89PNG\r\n\x1a\n")
            )
            if not checks["png_ok"]:
                diagnostics["failure_reasons"].append(
                    f"png_check_failed: status={response.status_code} content_type={content_type}"
                )
    else:
        diagnostics["failure_reasons"].append("chart_url_missing")

    markdown = chart.get("markdown")
    answer = payload.get("answer") or ""
    checks["markdown_ok"] = isinstance(markdown, str) and markdown in answer
    if not checks["markdown_ok"]:
        diagnostics["failure_reasons"].append("chart_markdown_not_attached")

    for key, value in checks.items():
        if not value and key not in {
            "chart_generated",
            "status_ok",
            "tool_called",
            "sql_valid",
        }:
            if key == "chart_type_ok":
                diagnostics["failure_reasons"].append(
                    f"chart_type={chart.get('chart_type')!r}, expected {spec['chart_type']!r}"
                )
            elif key == "hue_ok":
                diagnostics["failure_reasons"].append("hue_required_but_missing")
            elif key == "rows_count_ok":
                diagnostics["failure_reasons"].append(
                    f"rows_used={chart.get('rows_used')}, expected {spec['expected_rows']}"
                )
    diagnostics["checks"] = checks
    return checks, diagnostics


def evaluate_chart_profile(
    *,
    base_url: str,
    profile: str,
    questions: list[dict[str, Any]],
    references: dict[str, list[tuple[Any, ...]]],
    conn: psycopg.Connection,
    timeout_s: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate all chart questions for one profile sequentially."""
    predictions: list[dict[str, Any]] = []
    with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=10.0)) as client:
        for index, item in enumerate(questions, start=1):
            started = time.perf_counter()
            payload: dict[str, Any] | None = None
            request_error: str | None = None
            try:
                response = client.post(
                    f"{base_url}/api/v1/ask",
                    json={
                        "question": item["question"],
                        "profile": profile,
                        "client": "eval",
                    },
                )
                response.raise_for_status()
                payload = response.json()
            except Exception as exc:  # noqa: BLE001 - transport/HTTP failure is a failed answer
                request_error = f"{type(exc).__name__}: {exc}"
            elapsed_ms = int(round((time.perf_counter() - started) * 1000))

            if payload is None:
                calls: list[dict[str, Any]] = []
                charts: list[dict[str, Any]] = []
                status = "error"
                error = request_error
                latency_ms = elapsed_ms
                total_tokens = 0
                request_id = None
                steps: list[dict[str, Any]] = []
                answer = None
            else:
                calls = extract_chart_tool_calls(payload)
                charts = payload.get("charts") or []
                status = payload.get("status", "error")
                error = payload.get("error")
                latency_ms = int(payload.get("latency_ms") or elapsed_ms)
                total_tokens = int((payload.get("tokens") or {}).get("total_tokens") or 0)
                request_id = payload.get("request_id")
                steps = (payload.get("trace") or {}).get("steps") or []
                answer = payload.get("answer")

            base_checks = _base_checks(payload or {}, calls)
            pairs = match_chart_calls(charts, calls)
            candidates: list[dict[str, Any]] = []
            best_checks: dict[str, bool] | None = None
            best_diagnostics: dict[str, Any] | None = None
            any_correct = False
            for chart, call_arguments in pairs:
                candidate_checks, diagnostics = evaluate_chart_candidate(
                    spec=item,
                    chart=chart,
                    call_arguments=call_arguments,
                    payload=payload or {},
                    reference_rows=references[item["id"]],
                    conn=conn,
                    client=client,
                    base_url=base_url,
                    base_checks=base_checks,
                )
                candidate_correct = all(candidate_checks[key] for key in CHECK_KEYS)
                diagnostics["correct"] = candidate_correct
                candidates.append(diagnostics)
                if candidate_correct:
                    any_correct = True
                if best_checks is None or sum(candidate_checks.values()) > sum(
                    best_checks.values()
                ):
                    best_checks = candidate_checks
                    best_diagnostics = diagnostics
            if best_checks is None:
                best_checks = base_checks
                failure_reasons = []
                if not base_checks["status_ok"]:
                    failure_reasons.append("request_failed")
                if not base_checks["tool_called"]:
                    failure_reasons.append("generate_chart_not_called")
                elif not base_checks["chart_generated"]:
                    failure_reasons.append("chart_not_generated")
                best_diagnostics = {
                    "chart": None,
                    "failure_reasons": failure_reasons,
                    "checks": best_checks,
                }

            correct = status == "ok" and any_correct
            if not correct and best_diagnostics is not None:
                failure_reasons = best_diagnostics.get("failure_reasons") or []
            else:
                failure_reasons = []
            chart_steps = [
                step for step in steps if step.get("tool_name") == "generate_chart"
            ]
            invalid_chart_calls = sum(
                1
                for step in chart_steps
                if step.get("sql_status") not in ("valid", None) or step.get("error")
            )
            record = {
                "id": item["id"],
                "group": item["group"],
                "question": item["question"],
                "expected_chart_type": item["chart_type"],
                "expected_rows": item["expected_rows"],
                "correct": correct,
                "status": status,
                "error": error,
                "answer": answer,
                "latency_ms": latency_ms,
                "total_tokens": total_tokens,
                "request_id": request_id,
                "chart_tool_calls": len(calls),
                "invalid_chart_tool_calls": invalid_chart_calls,
                "charts": charts,
                "generate_chart_calls": [
                    call.get("arguments") for call in calls
                ],
                "checks": best_checks,
                "failure_reasons": failure_reasons,
                "candidates": candidates,
            }
            predictions.append(record)
            mark = "OK" if correct else "FAIL"
            print(
                f"[{profile}] {index:02d}/{len(questions)} {item['id']} {mark} "
                f"type={item['chart_type']} rows={item['expected_rows']} "
                f"charts={len(charts)} calls={len(calls)} latency={latency_ms}ms "
                f"reasons={failure_reasons}",
                flush=True,
            )
    return predictions, compute_chart_metrics(predictions)


def log_to_mlflow(
    *,
    profile: str,
    profile_info: dict[str, Any],
    predictions: list[dict[str, Any]],
    metrics: dict[str, Any],
    questions_path: Path,
    output_dir: Path,
    experiment: str,
    tracking_uri: str,
    git_commit: str,
) -> str:
    """Log chart evaluation params, metrics, tags, and artifacts to MLflow."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = f"{profile}-charts-{timestamp}"
    with mlflow.start_run(run_name=run_name) as run:
        params = {
            "profile": profile,
            "model": profile_info.get("model"),
            "prompt_version": profile_info.get("prompt_version"),
            "temperature": profile_info.get("temperature"),
            "top_p": profile_info.get("top_p"),
            "max_tool_rounds": profile_info.get("max_tool_rounds"),
            "num_ctx": profile_info.get("num_ctx"),
            "max_output_tokens": profile_info.get("max_output_tokens"),
            "think": str(profile_info.get("think")).lower(),
            "total_questions": metrics["total_questions"],
            "questions_sha256": file_sha256(questions_path),
            "dataset_sha256": DATASET_SHA256,
            "git_commit": git_commit,
        }
        mlflow.log_params(params)
        mlflow.set_tags(
            {
                "profile": profile,
                "stage": "chart_evaluation",
                "test_set": "retailrocket-charts-10-v1",
            }
        )
        metric_values = {
            "chart_accuracy": metrics["chart_accuracy"],
            "chart_generated_rate": metrics["chart_generated_rate"],
            "tool_called_rate": metrics["tool_called_rate"],
            "sql_valid_rate": metrics["sql_valid_rate"],
            "chart_type_ok_rate": metrics["chart_type_ok_rate"],
            "hue_ok_rate": metrics["hue_ok_rate"],
            "rows_count_ok_rate": metrics["rows_count_ok_rate"],
            "data_match_rate": metrics["data_match_rate"],
            "png_ok_rate": metrics["png_ok_rate"],
            "markdown_ok_rate": metrics["markdown_ok_rate"],
            "service_failure_rate": metrics["service_failure_rate"],
            "avg_chart_calls_per_question": metrics["avg_chart_calls_per_question"],
            "total_chart_tool_calls": metrics["total_chart_tool_calls"],
            "invalid_chart_tool_calls": metrics["invalid_chart_tool_calls"],
            "avg_latency_ms": metrics["avg_latency_ms"],
            "p95_latency_ms": metrics["p95_latency_ms"],
            "total_tokens": metrics["total_tokens"],
            "avg_total_tokens": metrics["avg_total_tokens"],
        }
        for group, data in metrics["group_accuracy"].items():
            metric_values[f"chart_accuracy_{group}"] = data["accuracy"]
        for name, value in metric_values.items():
            if value is not None:
                mlflow.log_metric(name, float(value))
        predictions_path = output_dir / f"{profile}_chart_predictions.jsonl"
        with predictions_path.open("w", encoding="utf-8") as handle:
            for record in predictions:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        mlflow.log_artifact(str(predictions_path), artifact_path="predictions")
        summary = {
            "run_id": run.info.run_id,
            "profile": profile,
            "params": params,
            "metrics": metrics,
            "run_name": run_name,
        }
        summary_path = output_dir / f"{profile}_chart_summary.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        mlflow.log_artifact(str(summary_path), artifact_path="summary")
    return run.info.run_id


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiles",
        default=os.getenv("CHART_EVAL_PROFILES", "baseline,prompt_v2,prompt_v2_temp0,final"),
        help="Comma-separated inference profiles",
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.getenv("EVAL_OUTPUT_DIR", str(EVAL_DIR / "results"))),
    )
    parser.add_argument(
        "--experiment",
        default=os.getenv("MLFLOW_CHART_EXPERIMENT", "retailrocket-agent-chart-eval"),
    )
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument(
        "--timeout", type=float, default=float(os.getenv("EVAL_REQUEST_TIMEOUT_S", "300"))
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_url = os.getenv("INFERENCE_URL", "http://localhost:8000").rstrip("/")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    git_commit = os.getenv("GIT_COMMIT", "unknown")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    questions = load_chart_questions(args.questions)
    if args.limit is not None:
        questions = questions[: args.limit]
    profiles = [name.strip() for name in args.profiles.split(",") if name.strip()]
    if not profiles:
        raise SystemExit("No profiles requested")

    with httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
        available = fetch_profiles(base_url, client)
    missing = [name for name in profiles if name not in available]
    if missing:
        raise SystemExit(f"Profiles not found on inference service: {missing}")

    with connect_db() as conn:
        references = load_reference_results(conn, questions)
        print(
            f"Evaluating {len(questions)} chart questions for profiles={profiles} at {base_url}",
            flush=True,
        )
        for profile in profiles:
            started = time.time()
            predictions, metrics = evaluate_chart_profile(
                base_url=base_url,
                profile=profile,
                questions=questions,
                references=references,
                conn=conn,
                timeout_s=args.timeout,
            )
            metrics["generated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
            metrics["profile"] = profile
            run_id = None
            if not args.no_mlflow:
                run_id = log_to_mlflow(
                    profile=profile,
                    profile_info=available[profile],
                    predictions=predictions,
                    metrics=metrics,
                    questions_path=args.questions,
                    output_dir=args.output_dir,
                    experiment=args.experiment,
                    tracking_uri=tracking_uri,
                    git_commit=git_commit,
                )
            result = {
                "profile": profile,
                "run_id": run_id,
                "params": available[profile],
                "metrics": metrics,
                "predictions": predictions,
            }
            local_path = args.output_dir / f"chart_{profile}_result.json"
            local_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(
                f"[{profile}] CHARTS DONE chart_accuracy={metrics['chart_accuracy']} "
                f"generated={metrics['chart_generated_rate']} "
                f"data={metrics['data_match_rate']} png={metrics['png_ok_rate']} "
                f"elapsed={time.time() - started:.1f}s run_id={run_id} local={local_path}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
