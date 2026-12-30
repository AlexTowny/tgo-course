"""One-shot loader: download dataset files, prepare Greenplum, and load the data."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import time
from pathlib import Path

import kagglehub
import psycopg
from psycopg import sql

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("loader")

DATASET_HANDLE = os.getenv(
    "KAGGLE_DATASET", "retailrocket/ecommerce-dataset/versions/1"
)
DATASET_FILE = os.getenv("KAGGLE_FILE", "events.csv")
EVENTS_CSV = Path(os.getenv("EVENTS_CSV", "/data/raw/events.csv"))
DATA_SOURCE = os.getenv("DATA_SOURCE", "kaggle").strip().lower()
EXPECTED_SHA256 = os.getenv(
    "EXPECTED_SHA256",
    "3745aa83238b1e6d44d8fda209807899f420084398f94ddf745f3cbcfecbf9e7",
)
EXPECTED_HEADER = "timestamp,visitorid,event,itemid,transactionid"
EXPECTED_ITEM_PROPERTIES_HEADER = "timestamp,itemid,property,value"
ITEM_PROPERTIES_SPECS = (
    (
        "item_properties_part1.csv",
        Path(
            os.getenv(
                "ITEM_PROPERTIES_PART1_CSV",
                "/data/raw/item_properties_part1.csv",
            )
        ),
        os.getenv(
            "EXPECTED_ITEM_PROPERTIES_PART1_SHA256",
            "30aad5aeca58b2dc27dcc73e1708565f5818e45adb3eb57401f91e87355b0b81",
        ),
    ),
    (
        "item_properties_part2.csv",
        Path(
            os.getenv(
                "ITEM_PROPERTIES_PART2_CSV",
                "/data/raw/item_properties_part2.csv",
            )
        ),
        os.getenv(
            "EXPECTED_ITEM_PROPERTIES_PART2_SHA256",
            "d5e7d1a91dc40f522aeb596b267e6c87d8aed689a7192d12369cfb165eb987e5",
        ),
    ),
)
FORCE_RELOAD = os.getenv("FORCE_RELOAD", "0").strip().lower() in {"1", "true", "yes"}

GP_HOST = os.getenv("GP_HOST", "greenplum")
GP_PORT = int(os.getenv("GP_PORT", "5432"))
GP_ADMIN_USER = os.getenv("GP_ADMIN_USER", "gpadmin")
GP_ADMIN_PASSWORD = os.getenv("GP_ADMIN_PASSWORD", "123456")
GP_DATABASE = os.getenv("GP_DATABASE", "events")
GP_READONLY_USER = os.getenv("GP_READONLY_USER", "agent_ro")
GP_READONLY_PASSWORD = os.getenv("GP_READONLY_PASSWORD", "agent_ro_password")
GP_WRITER_USER = os.getenv("GP_WRITER_USER", "agent_writer")
GP_WRITER_PASSWORD = os.getenv("GP_WRITER_PASSWORD", "agent_writer_password")
DATASET_VERSION = "1"
DATASET_SOURCE = "https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset"

ANALYTICS_DDL = """
CREATE SCHEMA IF NOT EXISTS analytics;
CREATE TABLE IF NOT EXISTS analytics.events (
    occurred_at    timestamptz NOT NULL,
    visitor_id     bigint      NOT NULL,
    event_type     text        NOT NULL,
    item_id        bigint      NOT NULL,
    transaction_id bigint
) DISTRIBUTED BY (visitor_id);

COMMENT ON TABLE analytics.events IS
  'RetailRocket behavioural events (events.csv), May-September 2015, UTC';
COMMENT ON COLUMN analytics.events.occurred_at IS
  'Event time in UTC, converted from Unix epoch milliseconds';
COMMENT ON COLUMN analytics.events.visitor_id IS 'Anonymous visitor identifier';
COMMENT ON COLUMN analytics.events.event_type IS
  'One of view, addtocart, transaction';
COMMENT ON COLUMN analytics.events.item_id IS 'Item identifier';
COMMENT ON COLUMN analytics.events.transaction_id IS
  'Transaction identifier, set only for transaction events; shared by items in the same transaction';

CREATE TABLE IF NOT EXISTS analytics.item_properties (
    observed_at timestamptz NOT NULL,
    item_id     bigint      NOT NULL,
    property    text        NOT NULL,
    value       text        NOT NULL
) DISTRIBUTED BY (item_id);

COMMENT ON TABLE analytics.item_properties IS
  'Raw RetailRocket item_properties_part1/part2 snapshots (20,275,902 rows)';

CREATE TABLE IF NOT EXISTS analytics.item_prices (
    observed_at timestamptz  NOT NULL,
    item_id     bigint       NOT NULL,
    price       numeric(18,2) NOT NULL
) DISTRIBUTED BY (item_id);

COMMENT ON TABLE analytics.item_prices IS
  'Parsed price snapshots from item_properties property 790 (n-prefixed decimal values)';

CREATE TABLE IF NOT EXISTS analytics.item_categories (
    observed_at timestamptz NOT NULL,
    item_id     bigint      NOT NULL,
    category_id bigint      NOT NULL
) DISTRIBUTED BY (item_id);

COMMENT ON TABLE analytics.item_categories IS
  'Parsed category snapshots from item_properties property categoryid';

CREATE INDEX IF NOT EXISTS idx_item_prices_item_time
  ON analytics.item_prices (item_id, observed_at DESC);

CREATE INDEX IF NOT EXISTS idx_item_categories_item_time
  ON analytics.item_categories (item_id, observed_at DESC);
"""

SERVICE_DDL = """
CREATE SCHEMA IF NOT EXISTS service;

CREATE TABLE IF NOT EXISTS service.query_logs (
    request_id          text        NOT NULL,
    created_at          timestamptz NOT NULL,
    question            text        NOT NULL,
    answer              text,
    status              text        NOT NULL,
    profile             text        NOT NULL,
    prompt_version      text        NOT NULL,
    model               text        NOT NULL,
    client              text        NOT NULL,
    latency_ms          integer     NOT NULL,
    prompt_tokens       integer     NOT NULL,
    completion_tokens   integer     NOT NULL,
    total_tokens        integer     NOT NULL,
    llm_calls           integer     NOT NULL,
    sql_calls           integer     NOT NULL,
    valid_sql_calls     integer     NOT NULL,
    rejected_sql_calls  integer     NOT NULL,
    error               text
) DISTRIBUTED BY (request_id);

CREATE TABLE IF NOT EXISTS service.agent_steps (
    request_id        text        NOT NULL,
    step_no           integer     NOT NULL,
    kind              text        NOT NULL,
    tool_name         text,
    sql_text          text,
    sql_status        text,
    error             text,
    duration_ms       integer     NOT NULL,
    prompt_tokens     integer     NOT NULL,
    completion_tokens integer     NOT NULL,
    created_at        timestamptz NOT NULL DEFAULT now()
) DISTRIBUTED RANDOMLY;

CREATE TABLE IF NOT EXISTS service.ingest_meta (
    key   text NOT NULL,
    value text NOT NULL
) DISTRIBUTED BY (key);
"""


def admin_dsn(database: str) -> str:
    """Connection string for the Greenplum administrator."""
    return psycopg.conninfo.make_conninfo(
        host=GP_HOST,
        port=GP_PORT,
        dbname=database,
        user=GP_ADMIN_USER,
        password=GP_ADMIN_PASSWORD,
        connect_timeout=10,
        application_name="course-work-loader",
    )


def wait_for_greenplum(timeout_s: int = 180) -> None:
    """Wait until the coordinator accepts connections."""
    deadline = time.monotonic() + timeout_s
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with psycopg.connect(admin_dsn("postgres"), connect_timeout=5) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT version()")
                    logger.info("Greenplum is ready: %s", cur.fetchone()[0])
                    return
        except Exception as exc:  # noqa: BLE001 - startup race with the database
            last_error = exc
            time.sleep(3)
    raise RuntimeError(f"Greenplum did not become ready in {timeout_s}s: {last_error}")


def ensure_database() -> None:
    """Create the target database if it does not exist."""
    with psycopg.connect(admin_dsn("postgres"), autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (GP_DATABASE,))
            if cur.fetchone() is None:
                cur.execute(
                    sql.SQL("CREATE DATABASE {}").format(sql.Identifier(GP_DATABASE))
                )
                logger.info("Created database %s", GP_DATABASE)


def ensure_role(conn: psycopg.Connection, name: str, password: str) -> None:
    """Create a login role or update its password."""
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (name,))
        exists = cur.fetchone() is not None
        if exists:
            cur.execute(
                sql.SQL("ALTER ROLE {} WITH LOGIN PASSWORD {}").format(
                    sql.Identifier(name), sql.Literal(password)
                )
            )
            logger.info("Updated role %s", name)
        else:
            cur.execute(
                sql.SQL("CREATE ROLE {} WITH LOGIN PASSWORD {}").format(
                    sql.Identifier(name), sql.Literal(password)
                )
            )
            logger.info("Created role %s", name)


def bootstrap_database() -> None:
    """Create roles, schemas, tables, and access grants."""
    with psycopg.connect(admin_dsn(GP_DATABASE), autocommit=True) as conn:
        ensure_role(conn, GP_READONLY_USER, GP_READONLY_PASSWORD)
        ensure_role(conn, GP_WRITER_USER, GP_WRITER_PASSWORD)

        with conn.cursor() as cur:
            cur.execute("SET TIME ZONE 'UTC'")
            for statement in ANALYTICS_DDL.split(";\n"):
                if statement.strip():
                    cur.execute(statement)
            for statement in SERVICE_DDL.split(";\n"):
                if statement.strip():
                    cur.execute(statement)

            grants = [
                sql.SQL("REVOKE ALL ON DATABASE {} FROM PUBLIC").format(
                    sql.Identifier(GP_DATABASE)
                ),
                sql.SQL("GRANT CONNECT ON DATABASE {} TO {}, {}").format(
                    sql.Identifier(GP_DATABASE),
                    sql.Identifier(GP_READONLY_USER),
                    sql.Identifier(GP_WRITER_USER),
                ),
                sql.SQL("REVOKE CREATE ON SCHEMA public FROM PUBLIC"),
                sql.SQL("REVOKE ALL ON SCHEMA analytics FROM PUBLIC, {}").format(
                    sql.Identifier(GP_WRITER_USER)
                ),
                sql.SQL("GRANT USAGE ON SCHEMA analytics TO {}").format(
                    sql.Identifier(GP_READONLY_USER)
                ),
                sql.SQL(
                    "REVOKE ALL ON analytics.events, analytics.item_properties, "
                    "analytics.item_prices, analytics.item_categories FROM PUBLIC, {}"
                ).format(sql.Identifier(GP_WRITER_USER)),
                sql.SQL(
                    "GRANT SELECT ON analytics.events, analytics.item_properties, "
                    "analytics.item_prices, analytics.item_categories TO {}"
                ).format(sql.Identifier(GP_READONLY_USER)),
                sql.SQL("REVOKE ALL ON SCHEMA service FROM PUBLIC, {}").format(
                    sql.Identifier(GP_READONLY_USER)
                ),
                sql.SQL("GRANT USAGE ON SCHEMA service TO {}").format(
                    sql.Identifier(GP_WRITER_USER)
                ),
                sql.SQL("REVOKE CREATE ON SCHEMA service FROM {}").format(
                    sql.Identifier(GP_WRITER_USER)
                ),
                sql.SQL("REVOKE ALL ON service.query_logs, service.agent_steps FROM PUBLIC, {}").format(
                    sql.Identifier(GP_READONLY_USER)
                ),
                sql.SQL(
                    "GRANT SELECT, INSERT ON service.query_logs, service.agent_steps TO {}"
                ).format(sql.Identifier(GP_WRITER_USER)),
                sql.SQL("REVOKE ALL ON service.ingest_meta FROM PUBLIC, {}, {}").format(
                    sql.Identifier(GP_READONLY_USER), sql.Identifier(GP_WRITER_USER)
                ),
            ]
            for statement in grants:
                cur.execute(statement)
            logger.info("Schemas, tables, and grants are ready")


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_events_csv() -> None:
    """Download only events.csv from Kaggle or require an existing local file."""
    if EVENTS_CSV.exists() and EVENTS_CSV.stat().st_size > 0:
        logger.info("Using existing dataset file %s", EVENTS_CSV)
    elif DATA_SOURCE == "local":
        raise FileNotFoundError(
            f"DATA_SOURCE=local but {EVENTS_CSV} does not exist"
        )
    elif DATA_SOURCE == "kaggle":
        EVENTS_CSV.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading only %s from %s", DATASET_FILE, DATASET_HANDLE)
        kagglehub.dataset_download(
            DATASET_HANDLE, path=DATASET_FILE, output_dir=str(EVENTS_CSV.parent)
        )
        if not EVENTS_CSV.exists():
            raise FileNotFoundError(
                f"kagglehub finished but {EVENTS_CSV} was not found"
            )
    else:
        raise ValueError(f"Unsupported DATA_SOURCE={DATA_SOURCE!r}")

    with EVENTS_CSV.open("r", encoding="utf-8") as handle:
        header = handle.readline().strip()
    if header != EXPECTED_HEADER:
        raise ValueError(f"Unexpected CSV header: {header!r}")
    actual_sha = sha256_file(EVENTS_CSV)
    if EXPECTED_SHA256 and actual_sha != EXPECTED_SHA256:
        raise ValueError(
            f"events.csv checksum mismatch: expected {EXPECTED_SHA256}, got {actual_sha}"
        )
    logger.info("events.csv verified, sha256=%s", actual_sha)


def ensure_item_properties_csvs() -> None:
    """Download the two item_properties CSV parts or require local files."""
    for filename, path, expected_sha in ITEM_PROPERTIES_SPECS:
        if not path.exists() or path.stat().st_size == 0:
            if DATA_SOURCE == "local":
                raise FileNotFoundError(
                    f"DATA_SOURCE=local but {path} does not exist"
                )
            if DATA_SOURCE != "kaggle":
                raise ValueError(f"Unsupported DATA_SOURCE={DATA_SOURCE!r}")
            path.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Downloading only %s from %s", filename, DATASET_HANDLE)
            try:
                kagglehub.dataset_download(
                    DATASET_HANDLE, path=filename, output_dir=str(path.parent)
                )
            except Exception:  # noqa: BLE001 - some kagglehub versions only support full downloads
                logger.exception(
                    "Targeted download of %s failed; downloading the dataset archive",
                    filename,
                )
                kagglehub.dataset_download(DATASET_HANDLE, output_dir=str(path.parent))
                if not path.exists():
                    matches = list(path.parent.rglob(filename))
                    if matches:
                        shutil.move(str(matches[0]), str(path))
            if not path.exists():
                raise FileNotFoundError(
                    f"kagglehub finished but {path} was not found"
                )
        else:
            logger.info("Using existing dataset file %s", path)

        with path.open("r", encoding="utf-8") as handle:
            header = handle.readline().strip()
        if header != EXPECTED_ITEM_PROPERTIES_HEADER:
            raise ValueError(f"Unexpected CSV header in {path.name}: {header!r}")
        actual_sha = sha256_file(path)
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"{path.name} checksum mismatch: expected {expected_sha}, got {actual_sha}"
            )
        logger.info("%s verified, sha256=%s", path.name, actual_sha)


def get_meta(conn: psycopg.Connection, key: str) -> str | None:
    """Read a value from the ingestion metadata table."""
    with conn.cursor() as cur:
        cur.execute("SELECT value FROM service.ingest_meta WHERE key = %s", (key,))
        row = cur.fetchone()
    return row[0] if row else None


def set_meta(conn: psycopg.Connection, key: str, value: str) -> None:
    """Insert or replace an ingestion metadata value."""
    with conn.cursor() as cur:
        cur.execute("DELETE FROM service.ingest_meta WHERE key = %s", (key,))
        cur.execute(
            "INSERT INTO service.ingest_meta (key, value) VALUES (%s, %s)",
            (key, value),
        )


def load_events(sha256: str) -> None:
    """Load events.csv into Greenplum through a staging table and COPY."""
    with psycopg.connect(admin_dsn(GP_DATABASE), autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SET TIME ZONE 'UTC'")
            cur.execute("SELECT COUNT(*) FROM analytics.events")
            current_rows = cur.fetchone()[0]
        previous_sha = get_meta(conn, "events_sha256")
        if not FORCE_RELOAD and previous_sha == sha256 and current_rows > 0:
            logger.info(
                "Dataset already loaded (%d rows, sha256 matches), skipping reload",
                current_rows,
            )
            return

        logger.info("Loading events.csv into Greenplum; this can take a few minutes")
        with conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS analytics.events_stage")
            cur.execute(
                """
                CREATE TABLE analytics.events_stage (
                    ts_ms              bigint NOT NULL,
                    visitor_id         bigint NOT NULL,
                    event_type         text   NOT NULL,
                    item_id            bigint NOT NULL,
                    transaction_raw    text
                ) DISTRIBUTED RANDOMLY
                """
            )
            copy_sql = (
                "COPY analytics.events_stage "
                "(ts_ms, visitor_id, event_type, item_id, transaction_raw) "
                "FROM STDIN WITH (FORMAT csv)"
            )
            with EVENTS_CSV.open("rb") as handle:
                handle.readline()  # skip header
                with cur.copy(copy_sql) as copy:
                    while chunk := handle.read(4 * 1024 * 1024):
                        copy.write(chunk)

            cur.execute(
                "SELECT event_type, COUNT(*) FROM analytics.events_stage GROUP BY event_type"
            )
            counts = dict(cur.fetchall())
            if set(counts) - {"view", "addtocart", "transaction"}:
                raise ValueError(f"Unexpected event types in events.csv: {counts}")
            cur.execute(
                """
                SELECT
                    COUNT(*) FILTER (
                        WHERE event_type = 'transaction'
                          AND (transaction_raw IS NULL OR transaction_raw = '')
                    ) AS transactions_without_id,
                    COUNT(*) FILTER (
                        WHERE event_type <> 'transaction'
                          AND transaction_raw IS NOT NULL
                          AND transaction_raw <> ''
                    ) AS non_transactions_with_id
                FROM analytics.events_stage
                """
            )
            bad_tx, bad_non_tx = cur.fetchone()
            if bad_tx or bad_non_tx:
                raise ValueError(
                    "transaction_id does not match event types: "
                    f"transactions_without_id={bad_tx}, non_transactions_with_id={bad_non_tx}"
                )

            cur.execute("TRUNCATE analytics.events")
            cur.execute(
                """
                INSERT INTO analytics.events
                    (occurred_at, visitor_id, event_type, item_id, transaction_id)
                SELECT
                    to_timestamp(ts_ms::double precision / 1000.0),
                    visitor_id,
                    event_type,
                    item_id,
                    NULLIF(transaction_raw, '')::bigint
                FROM analytics.events_stage
                """
            )
            cur.execute("DROP TABLE analytics.events_stage")
            cur.execute("ANALYZE analytics.events")
            cur.execute("SELECT COUNT(*), MIN(occurred_at), MAX(occurred_at) FROM analytics.events")
            loaded_rows, min_ts, max_ts = cur.fetchone()
            if loaded_rows != sum(counts.values()):
                raise RuntimeError(
                    f"Row count mismatch after load: staged {sum(counts.values())}, loaded {loaded_rows}"
                )
            set_meta(conn, "events_sha256", sha256)
            set_meta(conn, "events_rows", str(loaded_rows))
            set_meta(conn, "events_source", DATASET_SOURCE)
            set_meta(conn, "kaggle_handle", DATASET_HANDLE)
            set_meta(conn, "dataset_version", DATASET_VERSION)
            set_meta(conn, "loaded_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        logger.info(
            "Loaded %d events (%s UTC .. %s UTC); by type: %s",
            loaded_rows,
            min_ts,
            max_ts,
            counts,
        )


def load_item_properties() -> None:
    """Load raw item_properties CSVs and parsed price/category tables."""
    paths = [spec[1] for spec in ITEM_PROPERTIES_SPECS]
    hashes = [sha256_file(path) for path in paths]
    combined_sha = ":".join(hashes)

    with psycopg.connect(admin_dsn(GP_DATABASE), autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM analytics.item_properties")
            current_raw = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM analytics.item_prices")
            current_prices = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM analytics.item_categories")
            current_categories = cur.fetchone()[0]
        previous_sha = get_meta(conn, "item_properties_sha256")
        if (
            not FORCE_RELOAD
            and previous_sha == combined_sha
            and current_raw > 0
            and current_prices > 0
            and current_categories > 0
        ):
            logger.info(
                "item_properties already loaded (%d raw, %d prices, %d categories), skipping",
                current_raw,
                current_prices,
                current_categories,
            )
            return

        logger.info(
            "Loading item_properties_part1/part2 into Greenplum; this can take a few minutes"
        )
        with conn.cursor() as cur:
            cur.execute("SET TIME ZONE 'UTC'")
            cur.execute("DROP TABLE IF EXISTS analytics.item_properties_stage")
            cur.execute(
                """
                CREATE TABLE analytics.item_properties_stage (
                    ts_ms    bigint NOT NULL,
                    item_id  bigint NOT NULL,
                    property text   NOT NULL,
                    value    text   NOT NULL
                ) DISTRIBUTED BY (item_id)
                """
            )
            copy_sql = (
                "COPY analytics.item_properties_stage "
                "(ts_ms, item_id, property, value) FROM STDIN WITH (FORMAT csv)"
            )
            with cur.copy(copy_sql) as copy:
                for path in paths:
                    with path.open("rb") as handle:
                        handle.readline()  # skip header
                        while chunk := handle.read(4 * 1024 * 1024):
                            copy.write(chunk)

            cur.execute(
                """
                SELECT
                    COUNT(*),
                    COUNT(*) FILTER (WHERE property = '790'),
                    COUNT(*) FILTER (WHERE property = 'categoryid'),
                    COUNT(*) FILTER (
                        WHERE property = '790'
                          AND value !~ '^n[0-9]+(\\.[0-9]+)?$'
                    ),
                    COUNT(*) FILTER (
                        WHERE property = 'categoryid'
                          AND value !~ '^[0-9]+$'
                    )
                FROM analytics.item_properties_stage
                """
            )
            total_rows, price_rows, category_rows, bad_prices, bad_categories = (
                cur.fetchone()
            )
            if not total_rows or not price_rows or not category_rows:
                raise ValueError("item_properties stage is empty or missing 790/categoryid")
            if bad_prices or bad_categories:
                raise ValueError(
                    "Unexpected item_properties value encoding: "
                    f"bad_prices={bad_prices}, bad_categories={bad_categories}"
                )

            cur.execute("TRUNCATE analytics.item_properties")
            cur.execute(
                """
                INSERT INTO analytics.item_properties
                    (observed_at, item_id, property, value)
                SELECT
                    to_timestamp(ts_ms::double precision / 1000.0),
                    item_id,
                    property,
                    value
                FROM analytics.item_properties_stage
                """
            )
            cur.execute("TRUNCATE analytics.item_prices")
            cur.execute(
                """
                INSERT INTO analytics.item_prices (observed_at, item_id, price)
                SELECT
                    to_timestamp(ts_ms::double precision / 1000.0),
                    item_id,
                    substring(value from 2)::numeric(18,2)
                FROM analytics.item_properties_stage
                WHERE property = '790'
                """
            )
            cur.execute("TRUNCATE analytics.item_categories")
            cur.execute(
                """
                INSERT INTO analytics.item_categories
                    (observed_at, item_id, category_id)
                SELECT
                    to_timestamp(ts_ms::double precision / 1000.0),
                    item_id,
                    value::bigint
                FROM analytics.item_properties_stage
                WHERE property = 'categoryid'
                """
            )
            cur.execute("DROP TABLE analytics.item_properties_stage")
            cur.execute("ANALYZE analytics.item_properties")
            cur.execute("ANALYZE analytics.item_prices")
            cur.execute("ANALYZE analytics.item_categories")
            cur.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM analytics.item_properties),
                    (SELECT COUNT(*) FROM analytics.item_prices),
                    (SELECT COUNT(*) FROM analytics.item_categories)
                """
            )
            loaded_raw, loaded_prices, loaded_categories = cur.fetchone()
            if (loaded_raw, loaded_prices, loaded_categories) != (
                total_rows,
                price_rows,
                category_rows,
            ):
                raise RuntimeError(
                    "Row count mismatch after item_properties load: "
                    f"staged={(total_rows, price_rows, category_rows)} "
                    f"loaded={(loaded_raw, loaded_prices, loaded_categories)}"
                )
            set_meta(conn, "item_properties_sha256", combined_sha)
            set_meta(conn, "item_properties_rows", str(loaded_raw))
            set_meta(conn, "item_prices_rows", str(loaded_prices))
            set_meta(conn, "item_categories_rows", str(loaded_categories))
            set_meta(conn, "item_properties_source", DATASET_SOURCE)
            set_meta(
                conn,
                "item_properties_loaded_at",
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
        logger.info(
            "Loaded item_properties: %d raw rows, %d price snapshots, %d category snapshots",
            loaded_raw,
            loaded_prices,
            loaded_categories,
        )


def main() -> None:
    """Run all loader stages in order."""
    wait_for_greenplum()
    ensure_events_csv()
    ensure_item_properties_csvs()
    ensure_database()
    bootstrap_database()
    sha256 = sha256_file(EVENTS_CSV)
    load_events(sha256)
    load_item_properties()
    logger.info("Loader finished successfully")


if __name__ == "__main__":
    main()
