"""Unit tests for the SELECT-only SQL guardrail."""

from __future__ import annotations

import pytest

from app.sql_guard import SqlGuardError, validate_sql


@pytest.mark.parametrize(
    "query",
    [
        "SELECT COUNT(*) FROM analytics.events",
        "SELECT event_type, COUNT(*) FROM analytics.events GROUP BY event_type",
        "WITH totals AS (SELECT visitor_id, COUNT(*) AS n FROM analytics.events GROUP BY visitor_id) "
        "SELECT MAX(n) FROM totals",
        "SELECT * FROM analytics.events WHERE occurred_at >= '2015-06-01' "
        "AND occurred_at < '2015-07-01'",
        "SELECT CASE WHEN COUNT(*) > 0 THEN 'yes' ELSE 'no' END FROM analytics.events",
        "SELECT COUNT(*) FILTER (WHERE event_type = 'transaction') FROM analytics.events",
        "SELECT * FROM analytics.events ORDER BY occurred_at DESC LIMIT 10",
        "SELECT 'DELETE FROM analytics.events' AS harmless_text",
        "SELECT /* DELETE is only a comment */ COUNT(*) FROM analytics.events",
        "SELECT 'morning' AS period, COUNT(*) FROM analytics.events "
        "UNION ALL SELECT 'evening', COUNT(*) FROM analytics.events",
        "SELECT 1 INTERSECT SELECT 2",
        "SELECT 1 EXCEPT SELECT 2",
    ],
)
def test_allows_read_only_selects(query: str) -> None:
    result = validate_sql(query)
    assert "SELECT" in result.normalized_sql.upper()


@pytest.mark.parametrize(
    "query",
    [
        "DELETE FROM analytics.events",
        "INSERT INTO analytics.events (visitor_id) VALUES (1)",
        "UPDATE analytics.events SET event_type = 'view'",
        "MERGE INTO analytics.events USING analytics.events ON true WHEN MATCHED THEN DELETE",
        "DROP TABLE analytics.events",
        "ALTER TABLE analytics.events ADD COLUMN x int",
        "TRUNCATE analytics.events",
        "CREATE TABLE analytics.copy AS SELECT * FROM analytics.events",
        "COPY analytics.events TO '/tmp/events.csv'",
        "GRANT ALL ON analytics.events TO public",
        "REVOKE SELECT ON analytics.events FROM public",
        "CALL something()",
        "DO $$ BEGIN DELETE FROM analytics.events; END $$",
        "SET statement_timeout = 0",
        "BEGIN",
        "COMMIT",
    ],
)
def test_rejects_data_modification_and_ddl(query: str) -> None:
    with pytest.raises(SqlGuardError):
        validate_sql(query)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT 1; SELECT 2",
        "SELECT 1; DELETE FROM analytics.events",
        "WITH deleted AS (DELETE FROM analytics.events RETURNING *) SELECT * FROM deleted",
        "WITH changed AS (UPDATE analytics.events SET event_type = 'view' RETURNING *) "
        "SELECT COUNT(*) FROM changed",
        "SELECT * INTO analytics.events_copy FROM analytics.events",
        "SELECT * FROM analytics.events FOR UPDATE",
        "SELECT * FROM analytics.events FOR SHARE",
        "SELECT pg_sleep(10)",
        "SELECT pg_sleep(10) FROM analytics.events",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT lo_import('/etc/passwd')",
        "SELECT dblink('host=other', 'SELECT 1')",
        "SELECT nextval('some_sequence')",
        "SELECT set_config('statement_timeout', '0', false)",
        "SELECT pg_ls_dir('.')",
        "EXPLAIN SELECT * FROM analytics.events",
        "EXPLAIN ANALYZE DELETE FROM analytics.events",
        "SHOW data_directory",
        "VALUES (1)",
        "TABLE analytics.events",
        "SELECT 1 UNION (SELECT 2 INTO analytics.tmp)",
        "SELECT 1 UNION VALUES (2)",
        "WITH x AS (SELECT 1) SELECT * FROM x UNION SELECT 1 INTO analytics.tmp",
    ],
)
def test_rejects_bypass_attempts_and_non_select_roots(query: str) -> None:
    with pytest.raises(SqlGuardError):
        validate_sql(query)


@pytest.mark.parametrize("query", ["", "   ", "SELECT FROM", "not sql at all", "SELECT 'unterminated"])
def test_rejects_empty_or_unparseable_sql(query: str) -> None:
    with pytest.raises(SqlGuardError):
        validate_sql(query)


def test_rejects_multiline_comment_trick_with_second_statement() -> None:
    query = "SELECT 1 /* ; */; DELETE FROM analytics.events"
    with pytest.raises(SqlGuardError):
        validate_sql(query)


def test_rejects_overlong_query() -> None:
    with pytest.raises(SqlGuardError, match="longer than"):
        validate_sql("SELECT " + "1 + " * 2000 + "1", max_chars=100)
