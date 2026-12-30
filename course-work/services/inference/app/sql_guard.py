"""SQL guardrail: only a single read-only SELECT statement may reach Greenplum."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sqlglot import exp, parse
from sqlglot.errors import ParseError, TokenError

_QUERY_MAX_CHARS = 5000

# Nodes that must never appear anywhere in the syntax tree, including inside a CTE.
_FORBIDDEN_NODE_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Merge",
    "Create",
    "Drop",
    "Alter",
    "TruncateTable",
    "Copy",
    "Grant",
    "Revoke",
    "Transaction",
    "Commit",
    "Rollback",
    "Set",
    "Use",
    "Call",
    "Execute",
    "Explain",
    "Show",
    "Pragma",
    "Into",
    "Lock",
    "Command",
    "LoadData",
    "Analyze",
    "Refresh",
    "Comment",
    "Kill",
    "Values",
)
_FORBIDDEN_NODE_TYPES = tuple(
    node_type
    for name in _FORBIDDEN_NODE_NAMES
    if (node_type := getattr(exp, name, None)) is not None
)

# Functions with side effects, file access, sleep, or sequence mutation.
_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "pg_sleep",
        "pg_sleep_for",
        "pg_sleep_until",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_ls_logdir",
        "pg_ls_waldir",
        "pg_ls_tmpdir",
        "pg_ls_archive_statusdir",
        "pg_ls_logicalmapdir",
        "pg_ls_logicalsnapdir",
        "pg_ls_replslotdir",
        "pg_stat_file",
        "pg_stat_reset",
        "pg_stat_reset_shared",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "pg_rotate_logfile",
        "pg_switch_wal",
        "pg_create_restore_point",
        "pg_start_backup",
        "pg_stop_backup",
        "pg_backup_start",
        "pg_backup_stop",
        "pg_advisory_lock",
        "pg_advisory_lock_shared",
        "pg_advisory_xact_lock",
        "pg_advisory_xact_lock_shared",
        "pg_try_advisory_lock",
        "pg_try_advisory_lock_shared",
        "pg_try_advisory_xact_lock",
        "pg_try_advisory_xact_lock_shared",
        "pg_advisory_unlock",
        "pg_advisory_unlock_shared",
        "pg_advisory_unlock_all",
        "set_config",
        "nextval",
        "setval",
        "currval",
        "lastval",
        "lo_import",
        "lo_export",
        "lo_create",
        "lo_unlink",
        "lo_from_bytea",
        "lo_open",
        "lo_close",
        "lowrite",
        "loread",
        "dblink",
        "dblink_exec",
        "dblink_connect",
        "dblink_connect_u",
        "dblink_disconnect",
        "dblink_send_query",
        "dblink_get_result",
    }
)

# A top-level query may be a plain SELECT or a read-only set operation over SELECTs.
_ALLOWED_QUERY_ROOTS = tuple(
    node_type
    for name in ("Select", "Union", "Intersect", "Except")
    if (node_type := getattr(exp, name, None)) is not None
)


@dataclass(frozen=True)
class GuardResult:
    """Result of a successful guardrail check."""

    normalized_sql: str


class SqlGuardError(ValueError):
    """Raised when SQL is rejected by the guardrail."""


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return node.name.lower()
    try:
        return node.sql_name().lower()
    except Exception:  # pragma: no cover - defensive for unusual extensions
        return node.key.lower()


def validate_sql(query: str, *, max_chars: int = _QUERY_MAX_CHARS) -> GuardResult:
    """Validate SQL and return a canonical single-statement SELECT.

    The function is deliberately fail-closed: parse errors, empty input, multiple
    statements, non-SELECT roots, data-modifying CTEs, SELECT INTO, row locks, and
    dangerous functions are all rejected.
    """
    if not isinstance(query, str) or not query.strip():
        raise SqlGuardError("Empty SQL query")
    if "\x00" in query:
        raise SqlGuardError("SQL query contains a NUL byte")
    if len(query) > max_chars:
        raise SqlGuardError(f"SQL query is longer than {max_chars} characters")

    # sqlglot parses the PostgreSQL shorthand "TABLE t" as SELECT * FROM t.
    # Reject it explicitly so that the outward grammar is SELECT/WITH only.
    starts_without_comments = re.sub(
        r"^(?:\s+|--[^\n]*(?:\n|$)|/\*.*?\*/)+", "", query, flags=re.DOTALL
    )
    if not re.match(r"(?i)^(select|with)\b", starts_without_comments):
        raise SqlGuardError("Only SELECT statements are allowed")

    try:
        statements = [statement for statement in parse(query, read="postgres") if statement is not None]
    except (ParseError, TokenError) as exc:
        raise SqlGuardError(f"SQL cannot be parsed: {exc}") from exc

    if len(statements) != 1:
        raise SqlGuardError("Exactly one SQL statement is allowed")
    statement = statements[0]

    if not isinstance(statement, _ALLOWED_QUERY_ROOTS):
        raise SqlGuardError("Only SELECT statements are allowed")

    for node in statement.walk():
        if isinstance(node, exp.Select):
            if node.args.get("into") is not None:
                raise SqlGuardError("SELECT INTO is not allowed")
            if node.args.get("locks"):
                raise SqlGuardError("Row locking clauses are not allowed")
        if isinstance(node, _FORBIDDEN_NODE_TYPES):
            raise SqlGuardError(f"Forbidden SQL construct: {node.key}")
        if isinstance(node, exp.Func) and _function_name(node) in _FORBIDDEN_FUNCTIONS:
            raise SqlGuardError(f"Forbidden SQL function: {_function_name(node)}")

    normalized = statement.sql(dialect="postgres")
    return GuardResult(normalized_sql=normalized)
