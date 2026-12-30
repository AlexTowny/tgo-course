"""Export MLflow runs, metrics, parameters, and prediction artifacts to local files."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.getenv("MLFLOW_EXPORT_DIR", "/export")),
    )
    parser.add_argument(
        "--experiment",
        default=os.getenv("MLFLOW_EXPERIMENT", "retailrocket-agent-eval"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(args.experiment)
    if experiment is None:
        print(f"Experiment {args.experiment!r} not found at {tracking_uri}")
        return 1
    runs = client.search_runs(
        [experiment.experiment_id], order_by=["attributes.start_time ASC"], max_results=1000
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    exported: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for run in runs:
        if run.info.status != "FINISHED":
            continue
        data = run.data
        record = {
            "run_id": run.info.run_id,
            "run_name": run.info.run_name,
            "status": run.info.status,
            "start_time": run.info.start_time,
            "end_time": run.info.end_time,
            "params": dict(data.params),
            "metrics": dict(data.metrics),
            "tags": dict(data.tags),
        }
        run_dir = args.output_dir / "runs" / f"{run.info.run_name}_{run.info.run_id[:8]}"
        run_dir.mkdir(parents=True, exist_ok=True)
        artifact_dir = run_dir / "artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        try:
            local_path = client.download_artifacts(run.info.run_id, "", dst_path=str(artifact_dir))
            record["artifact_path"] = str(Path(local_path).relative_to(args.output_dir))
        except Exception as exc:  # noqa: BLE001 - artifact backend may be unavailable
            record["artifact_error"] = f"{type(exc).__name__}: {exc}"
        (run_dir / "run.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        exported.append(record)
        rows.append(
            {
                "run_id": run.info.run_id,
                "run_name": run.info.run_name,
                "profile": data.params.get("profile", ""),
                "model": data.params.get("model", ""),
                "prompt_version": data.params.get("prompt_version", ""),
                "temperature": data.params.get("temperature", ""),
                "accuracy": data.metrics.get("accuracy", ""),
                "valid_query_rate": data.metrics.get("valid_query_rate", ""),
                "valid_sql_calls": data.metrics.get("valid_sql_calls", ""),
                "total_sql_calls": data.metrics.get("total_sql_calls", ""),
                "avg_latency_ms": data.metrics.get("avg_latency_ms", ""),
                "p95_latency_ms": data.metrics.get("p95_latency_ms", ""),
                "avg_total_tokens": data.metrics.get("avg_total_tokens", ""),
                "service_failure_rate": data.metrics.get("service_failure_rate", ""),
                "chart_accuracy": data.metrics.get("chart_accuracy", ""),
                "chart_generated_rate": data.metrics.get("chart_generated_rate", ""),
                "data_match_rate": data.metrics.get("data_match_rate", ""),
                "png_ok_rate": data.metrics.get("png_ok_rate", ""),
                "markdown_ok_rate": data.metrics.get("markdown_ok_rate", ""),
            }
        )

    (args.output_dir / "runs.json").write_text(
        json.dumps(exported, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if rows:
        with (args.output_dir / "runs_summary.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Exported {len(exported)} finished runs to {args.output_dir}")
    return 0 if exported else 1


if __name__ == "__main__":
    raise SystemExit(main())
