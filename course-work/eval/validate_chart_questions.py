"""Validate chart reference SQL, row counts, and numeric y values against Greenplum."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import psycopg

QUESTIONS = Path(__file__).resolve().with_name("chart_questions.jsonl")


def dsn() -> str:
    return psycopg.conninfo.make_conninfo(
        host=os.getenv("GP_HOST", "greenplum"),
        port=int(os.getenv("GP_PORT", "5432")),
        dbname=os.getenv("GP_DATABASE", "events"),
        user=os.getenv("GP_ADMIN_USER", "gpadmin"),
        password=os.getenv("GP_ADMIN_PASSWORD", "123456"),
        connect_timeout=10,
        application_name="course-work-validate-chart-questions",
    )


def is_numeric(value: object) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    return isinstance(value, (int, float)) or hasattr(value, "as_tuple")


def main() -> int:
    failures = 0
    checked = 0
    with psycopg.connect(dsn()) as conn:
        with conn.cursor() as cur:
            cur.execute("SET TIME ZONE 'UTC'")
            for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                cur.execute(item["reference_sql"])
                rows = cur.fetchall()
                checked += 1
                y_index = 2 if item.get("require_hue") else 1
                row_count_ok = len(rows) == int(item["expected_rows"])
                y_ok = bool(rows) and all(is_numeric(row[y_index]) for row in rows)
                ok = row_count_ok and y_ok
                if not ok:
                    failures += 1
                print(
                    f"{item['id']} {'OK' if ok else 'MISMATCH'} "
                    f"rows={len(rows)} expected_rows={item['expected_rows']} "
                    f"columns={[d.name for d in cur.description]}"
                )
    print(f"Checked {checked} chart reference queries, mismatches={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
