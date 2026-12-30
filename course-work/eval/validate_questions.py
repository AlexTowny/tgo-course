"""Validate reference SQL and expected answers directly against Greenplum."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import psycopg

QUESTIONS = Path(__file__).resolve().with_name("questions.jsonl")


def dsn() -> str:
    """Admin connection string for the analytics database."""
    return psycopg.conninfo.make_conninfo(
        host=os.getenv("GP_HOST", "greenplum"),
        port=int(os.getenv("GP_PORT", "5432")),
        dbname=os.getenv("GP_DATABASE", "events"),
        user=os.getenv("GP_ADMIN_USER", "gpadmin"),
        password=os.getenv("GP_ADMIN_PASSWORD", "123456"),
        connect_timeout=10,
        application_name="course-work-validate-questions",
    )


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
                sql = item.get("reference_sql")
                if not sql:
                    print(f"{item['id']} control expected={item['expected']!r} (no SQL)")
                    continue
                cur.execute(sql)
                value = cur.fetchone()[0]
                actual = str(value)
                checked += 1
                ok = actual == str(item["expected"])
                if not ok:
                    failures += 1
                print(
                    f"{item['id']} {'OK' if ok else 'MISMATCH'} "
                    f"expected={item['expected']!r} greenplum={actual!r}"
                )
    print(f"Checked {checked} reference queries, mismatches={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
