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
        "SELECT price FROM analytics.item_prices WHERE item_id = 59481 "
        "AND observed_at <= TIMESTAMP '2015-07-01 00:00:00' "
        "ORDER BY observed_at DESC LIMIT 1",
        "SELECT COUNT(DISTINCT category_id) FROM analytics.item_categories",
        "SELECT COUNT(*) FROM analytics.item_properties",
        "SELECT COUNT(*) FROM analytics.events AS e "
        "JOIN analytics.item_prices AS p ON p.item_id = e.item_id",
        "SELECT COUNT(DISTINCT e.item_id) FROM analytics.events AS e "
        "JOIN analytics.item_categories AS c ON c.item_id = e.item_id",
        "SELECT COUNT(DISTINCT p.item_id) FROM analytics.item_prices AS p "
        "JOIN analytics.item_categories AS c ON c.item_id = p.item_id",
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
        "UPDATE analytics.item_prices SET price = 0",
        "DELETE FROM analytics.item_categories",
        "DROP TABLE analytics.item_properties",
        "INSERT INTO analytics.item_properties VALUES (now(), 1, '790', 'n1.000')",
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


def test_allows_efficient_revenue_join_query() -> None:
    query = """
        WITH purchases AS (
            SELECT item_id, occurred_at, COUNT(*) AS purchase_count
            FROM analytics.events
            WHERE event_type = 'transaction'
              AND occurred_at >= TIMESTAMP '2015-06-01 00:00:00'
              AND occurred_at < TIMESTAMP '2015-07-01 00:00:00'
            GROUP BY item_id, occurred_at
        ), applicable AS (
            SELECT p.item_id, p.occurred_at, p.purchase_count,
                   MAX(ip.observed_at) AS observed_at
            FROM purchases AS p
            JOIN analytics.item_prices AS ip
              ON ip.item_id = p.item_id AND ip.observed_at <= p.occurred_at
            GROUP BY p.item_id, p.occurred_at, p.purchase_count
        )
        SELECT ROUND(SUM(ip.price * a.purchase_count), 2) AS total_revenue
        FROM applicable AS a
        JOIN analytics.item_prices AS ip
          ON ip.item_id = a.item_id AND ip.observed_at = a.observed_at
    """
    result = validate_sql(query)
    assert "analytics.item_prices" in result.normalized_sql
    assert "analytics.events" in result.normalized_sql
