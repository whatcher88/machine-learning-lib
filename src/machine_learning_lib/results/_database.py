"""Short project-local transactions. A connection never survives its file lock."""

import fcntl
from contextlib import contextmanager
from pathlib import Path

import duckdb

# Future migrations append to this tuple. Each migration and its version share one commit.
_MIGRATIONS = (
    """
    CREATE TABLE store_info (project_name VARCHAR NOT NULL, version INTEGER NOT NULL);
    CREATE TABLE runs (
        run_id VARCHAR PRIMARY KEY, request_id VARCHAR UNIQUE NOT NULL, request_hash VARCHAR NOT NULL,
        project_name VARCHAR NOT NULL, template VARCHAR NOT NULL, task VARCHAR NOT NULL,
        profile VARCHAR NOT NULL, backend VARCHAR NOT NULL,
        status VARCHAR CHECK (status IN ('running','completed','failed')),
        started_at TIMESTAMPTZ DEFAULT current_timestamp, finished_at TIMESTAMPTZ,
        plan JSON NOT NULL, scoring_fingerprint VARCHAR, summary JSON, failure VARCHAR
    );
    CREATE TABLE attempt_failures (
        event_id VARCHAR PRIMARY KEY, run_id VARCHAR NOT NULL, reason VARCHAR NOT NULL,
        failed_at TIMESTAMPTZ DEFAULT current_timestamp
    );
    CREATE TABLE metrics (
        run_id VARCHAR, split VARCHAR, metric VARCHAR, value DOUBLE NOT NULL, direction VARCHAR,
        PRIMARY KEY (run_id, split, metric)
    );
    CREATE TABLE artifacts (
        run_id VARCHAR, output_key VARCHAR, format VARCHAR NOT NULL, sha256 VARCHAR NOT NULL,
        size_bytes BIGINT NOT NULL, chunk_count BIGINT NOT NULL, origin VARCHAR NOT NULL,
        PRIMARY KEY (run_id, output_key)
    );
    CREATE TABLE artifact_chunks (
        sha256 VARCHAR, chunk_no BIGINT, payload BLOB NOT NULL, PRIMARY KEY (sha256, chunk_no)
    );
    CREATE SCHEMA outputs;
    CREATE TABLE task_tables (
        run_id VARCHAR, output_key VARCHAR, relation_name VARCHAR NOT NULL, descriptor JSON NOT NULL,
        PRIMARY KEY (run_id, output_key)
    );
    CREATE TABLE findings (
        finding_id VARCHAR PRIMARY KEY, run_id VARCHAR NOT NULL,
        created_at TIMESTAMPTZ DEFAULT current_timestamp, report JSON NOT NULL
    );
    CREATE TABLE sync_state (
        run_id VARCHAR PRIMARY KEY, manifest_sha256 VARCHAR, revision VARCHAR,
        last_success TIMESTAMPTZ, last_error VARCHAR
    );
    """,
    """
    CREATE TABLE attempts_v2 (
        run_id VARCHAR PRIMARY KEY, request_id VARCHAR NOT NULL, request_hash VARCHAR NOT NULL,
        project_name VARCHAR NOT NULL, template VARCHAR NOT NULL, task VARCHAR NOT NULL,
        profile VARCHAR NOT NULL, backend VARCHAR NOT NULL,
        status VARCHAR CHECK (status IN ('running','completed','failed')),
        started_at TIMESTAMPTZ DEFAULT current_timestamp, finished_at TIMESTAMPTZ,
        plan JSON NOT NULL, scoring_fingerprint VARCHAR, summary JSON, failure VARCHAR,
        attempt INTEGER NOT NULL DEFAULT 1, retry_of VARCHAR UNIQUE, UNIQUE(request_id, attempt)
    );
    INSERT INTO attempts_v2 SELECT *, 1, NULL FROM runs;
    DROP TABLE runs;
    ALTER TABLE attempts_v2 RENAME TO runs;
    """,
)


def _migrate(db, project_name: str, write: bool) -> None:
    tables = {
        row[0]
        for row in db.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_catalog = current_database() AND table_schema = 'main'"
        ).fetchall()
    }
    if "store_info" not in tables:
        if tables or not write:
            raise ValueError("Expected a project result store")
        db.execute(_MIGRATIONS[0])
        db.execute("INSERT INTO store_info VALUES (?, 1)", [project_name])
        version = 1
    else:
        owner, version = db.execute("SELECT project_name, version FROM store_info").fetchone()
        if owner != project_name:
            raise ValueError(
                f"Result store belongs to project {owner!r}, expected {project_name!r}"
            )
        if version < 1 or version > len(_MIGRATIONS):
            raise ValueError(f"Unsupported result store version {version}")
    if version < len(_MIGRATIONS):
        if not write:
            # All v1 read columns remain valid. Migrate on the first writer.
            return
        for index in range(version, len(_MIGRATIONS)):
            db.execute(_MIGRATIONS[index])
            db.execute("UPDATE store_info SET version = ?", [index + 1])


@contextmanager
def connection(path: Path, project_name: str, *, write: bool = False):
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.is_file():
        raise FileNotFoundError(path)
    # The lock encloses open and close as well as the transaction. A process with a
    # different DuckDB connection cannot enter between the last query and close.
    with path.with_name(path.name + ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        db = duckdb.connect(str(path), read_only=not write, config={"threads": 1})
        try:
            db.execute("BEGIN")
            _migrate(db, project_name, write)
            yield db
            db.execute("COMMIT")
        finally:
            # DuckDB rolls back an unfinished transaction when the connection closes.
            db.close()
