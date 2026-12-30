"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

from psycopg.conninfo import make_conninfo


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the inference service."""

    db_host: str
    db_port: int
    db_name: str
    readonly_user: str
    readonly_password: str
    writer_user: str
    writer_password: str
    ollama_base_url: str
    ollama_model: str
    ollama_timeout_s: int
    default_profile: str
    sql_statement_timeout_ms: int
    sql_row_limit: int
    sql_result_max_chars: int
    sql_query_max_chars: int

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings from the process environment."""
        return cls(
            db_host=os.getenv("GP_HOST", "greenplum"),
            db_port=_env_int("GP_PORT", 5432),
            db_name=os.getenv("GP_DATABASE", "events"),
            readonly_user=os.getenv("GP_READONLY_USER", "agent_ro"),
            readonly_password=os.getenv("GP_READONLY_PASSWORD", "agent_ro_password"),
            writer_user=os.getenv("GP_WRITER_USER", "agent_writer"),
            writer_password=os.getenv("GP_WRITER_PASSWORD", "agent_writer_password"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct"),
            ollama_timeout_s=_env_int("OLLAMA_TIMEOUT_S", 300),
            default_profile=os.getenv("DEFAULT_PROFILE", "final"),
            sql_statement_timeout_ms=_env_int("SQL_STATEMENT_TIMEOUT_MS", 10000),
            sql_row_limit=_env_int("SQL_ROW_LIMIT", 50),
            sql_result_max_chars=_env_int("SQL_RESULT_MAX_CHARS", 6000),
            sql_query_max_chars=_env_int("SQL_QUERY_MAX_CHARS", 5000),
        )

    def _dsn(self, user: str, password: str) -> str:
        return make_conninfo(
            host=self.db_host,
            port=self.db_port,
            dbname=self.db_name,
            user=user,
            password=password,
            connect_timeout=10,
            application_name="course-work-inference",
        )

    @property
    def readonly_dsn(self) -> str:
        """Connection string for the read-only analytics role."""
        return self._dsn(self.readonly_user, self.readonly_password)

    @property
    def writer_dsn(self) -> str:
        """Connection string for the append-only logging role."""
        return self._dsn(self.writer_user, self.writer_password)
