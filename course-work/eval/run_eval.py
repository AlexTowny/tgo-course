"""Run the evaluation question set against the inference HTTP API and log to MLflow."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from metrics import answers_match, compute_metrics, normalize_answer

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_QUESTIONS = EVAL_DIR / "questions.jsonl"
DATASET_SHA256 = os.getenv(
    "DATASET_SHA256",
    "3745aa83238b1e6d44d8fda209807899f420084398f94ddf745f3cbcfecbf9e7",
)


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Load and minimally validate the JSONL question set."""
    questions: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            for key in ("id", "group", "question", "expected"):
                if key not in item:
                    raise ValueError(f"{path}:{line_no} missing key {key!r}")
            questions.append(item)
    ids = [item["id"] for item in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question ids")
    return questions


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_profiles(base_url: str, client: httpx.Client) -> dict[str, dict[str, Any]]:
    """Read configured inference profiles from the service."""
    response = client.get(f"{base_url}/api/v1/profiles")
    response.raise_for_status()
    return {item["name"]: item for item in response.json()}


def call_inference(
    client: httpx.Client,
    base_url: str,
    question: str,
    profile: str,
) -> dict[str, Any]:
    """Send one evaluation question to the inference API."""
    response = client.post(
        f"{base_url}/api/v1/ask",
        json={"question": question, "profile": profile, "client": "eval"},
    )
    response.raise_for_status()
    return response.json()


def evaluate_profile(
    *,
    base_url: str,
    profile: str,
    questions: list[dict[str, Any]],
    timeout_s: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate all questions for one profile sequentially."""
    predictions: list[dict[str, Any]] = []
    with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=10.0)) as client:
        for index, item in enumerate(questions, start=1):
            started = time.perf_counter()
            payload: dict[str, Any] | None = None
            request_error: str | None = None
            try:
                payload = call_inference(client, base_url, item["question"], profile)
            except Exception as exc:  # noqa: BLE001 - any transport/HTTP failure is a failed answer
                request_error = f"{type(exc).__name__}: {exc}"
            elapsed_ms = int(round((time.perf_counter() - started) * 1000))

            if payload is None:
                predicted = None
                status = "error"
                sql_calls: list[dict[str, Any]] = []
                latency_ms = elapsed_ms
                total_tokens = 0
                error = request_error
                request_id = None
            else:
                predicted = payload.get("answer")
                status = payload.get("status", "error")
                sql_calls = payload.get("sql_calls") or []
                latency_ms = int(payload.get("latency_ms") or elapsed_ms)
                total_tokens = int((payload.get("tokens") or {}).get("total_tokens") or 0)
                error = payload.get("error")
                request_id = payload.get("request_id")

            correct = status == "ok" and answers_match(predicted, item["expected"])
            record = {
                "id": item["id"],
                "group": item["group"],
                "question": item["question"],
                "expected": item["expected"],
                "predicted": predicted,
                "normalized_predicted": normalize_answer(predicted),
                "normalized_expected": normalize_answer(item["expected"]),
                "correct": correct,
                "answer_correct": answers_match(predicted, item["expected"]),
                "status": status,
                "error": error,
                "latency_ms": latency_ms,
                "total_tokens": total_tokens,
                "request_id": request_id,
                "sql_calls": sql_calls,
            }
            predictions.append(record)
            mark = "OK" if correct else "FAIL"
            print(
                f"[{profile}] {index:02d}/{len(questions)} {item['id']} {mark} "
                f"expected={item['expected']!r} got={predicted!r} "
                f"sql={len(sql_calls)} latency={latency_ms}ms",
                flush=True,
            )
    return predictions, compute_metrics(predictions)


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
    """Log params, metrics, tags, and prediction artifacts to MLflow."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = f"{profile}-{timestamp}"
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
                "stage": "evaluation",
                "test_set": "retailrocket-events-item-properties-44-v1",
            }
        )
        metric_values = {
            "accuracy": metrics["accuracy"],
            "valid_query_rate": metrics["valid_query_rate"],
            "service_failure_rate": metrics["service_failure_rate"],
            "avg_sql_calls_per_question": metrics["avg_sql_calls_per_question"],
            "avg_latency_ms": metrics["avg_latency_ms"],
            "p95_latency_ms": metrics["p95_latency_ms"],
            "total_tokens": metrics["total_tokens"],
            "avg_total_tokens": metrics["avg_total_tokens"],
            "total_sql_calls": metrics["total_sql_calls"],
            "valid_sql_calls": metrics["valid_sql_calls"],
            "rejected_sql_calls": metrics["rejected_sql_calls"],
            "error_sql_calls": metrics["error_sql_calls"],
            "questions_without_sql": metrics["questions_without_sql"],
        }
        for group, data in metrics["group_accuracy"].items():
            metric_values[f"accuracy_{group}"] = data["accuracy"]
        for name, value in metric_values.items():
            if value is not None:
                mlflow.log_metric(name, float(value))
        if metrics["valid_query_rate"] is None:
            mlflow.set_tag("valid_query_rate_defined", "false")
        predictions_path = output_dir / f"{profile}_predictions.jsonl"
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
        summary_path = output_dir / f"{profile}_summary.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        mlflow.log_artifact(str(summary_path), artifact_path="summary")
    return run.info.run_id


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiles",
        default=os.getenv("EVAL_PROFILES", "baseline,prompt_v2,prompt_v2_temp0,final"),
        help="Comma-separated inference profiles",
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--limit", type=int, default=None, help="Optional question limit for smoke tests")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.getenv("EVAL_OUTPUT_DIR", str(EVAL_DIR / "results"))),
    )
    parser.add_argument("--experiment", default=os.getenv("MLFLOW_EXPERIMENT", "retailrocket-agent-eval"))
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging (local debugging)")
    parser.add_argument("--timeout", type=float, default=float(os.getenv("EVAL_REQUEST_TIMEOUT_S", "300")))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_url = os.getenv("INFERENCE_URL", "http://localhost:8000").rstrip("/")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    git_commit = os.getenv("GIT_COMMIT", "unknown")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions(args.questions)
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

    print(
        f"Evaluating {len(questions)} questions for profiles={profiles} at {base_url}",
        flush=True,
    )
    for profile in profiles:
        started = time.time()
        predictions, metrics = evaluate_profile(
            base_url=base_url,
            profile=profile,
            questions=questions,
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
        local_path = args.output_dir / f"{profile}_result.json"
        local_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[{profile}] DONE accuracy={metrics['accuracy']} "
            f"valid_query_rate={metrics['valid_query_rate']} "
            f"valid={metrics['valid_sql_calls']}/{metrics['total_sql_calls']} "
            f"elapsed={time.time() - started:.1f}s run_id={run_id} local={local_path}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
