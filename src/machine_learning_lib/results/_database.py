"""Short project-local transactions. A connection never survives its file lock."""

import fcntl
from contextlib import contextmanager
from pathlib import Path

import duckdb

# Derive the same ID before and after migration, including a retry imported on its own.
_LEGACY_ID = "'exp-' || left(sha256(request_id), 32)"
_LEGACY_TEST = """
    task != 'adversarial_validation'
    AND coalesce(json_extract_string(plan, '$.options.score_on'), 'test') = 'test'
"""
_LEGACY_EXPERIMENTS = """
    SELECT DISTINCT ON (experiment_id) experiment_id,
        coalesce(json_extract_string(plan, '$.experiment_label'), task || ' ' || template) AS name,
        coalesce(json_extract_string(plan, '$.hypothesis'),
                 json_extract_string(plan, '$.experiment_label'), task || ' ' || template) AS hypothesis,
        coalesce(json_extract_string(plan, '$.agent'), 'local') AS agent,
        NULL::VARCHAR AS baseline_run_id, NULL::BIGINT AS max_runs, NULL::BIGINT AS max_seconds,
        NULL::BIGINT AS max_test_runs, 'open' AS status, started_at AS created_at,
        NULL::TIMESTAMPTZ AS finished_at, NULL::VARCHAR AS best_run_id,
        NULL::VARCHAR AS conclusion, NULL::VARCHAR AS next_experiment
    FROM runs ORDER BY experiment_id, started_at, run_id
"""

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
    f"""
    CREATE TABLE experiments (
        experiment_id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL, hypothesis VARCHAR NOT NULL,
        agent VARCHAR NOT NULL, baseline_run_id VARCHAR,
        max_runs BIGINT CHECK (max_runs > 0), max_seconds BIGINT CHECK (max_seconds > 0),
        max_test_runs BIGINT CHECK (max_test_runs > 0),
        status VARCHAR NOT NULL DEFAULT 'open' CHECK (status IN ('open','completed','abandoned')),
        created_at TIMESTAMPTZ NOT NULL DEFAULT current_timestamp, finished_at TIMESTAMPTZ,
        best_run_id VARCHAR, conclusion VARCHAR, next_experiment VARCHAR
    );
    INSERT INTO experiments WITH runs AS (SELECT *, {_LEGACY_ID} AS experiment_id FROM runs)
        {_LEGACY_EXPERIMENTS};
    CREATE TABLE attempts_v3 (
        run_id VARCHAR PRIMARY KEY, request_id VARCHAR NOT NULL, request_hash VARCHAR NOT NULL,
        project_name VARCHAR NOT NULL, template VARCHAR NOT NULL, task VARCHAR NOT NULL,
        profile VARCHAR NOT NULL, backend VARCHAR NOT NULL,
        status VARCHAR CHECK (status IN ('running','completed','failed')),
        started_at TIMESTAMPTZ DEFAULT current_timestamp, finished_at TIMESTAMPTZ,
        plan JSON NOT NULL, scoring_fingerprint VARCHAR, summary JSON, failure VARCHAR,
        attempt INTEGER NOT NULL DEFAULT 1, retry_of VARCHAR UNIQUE, UNIQUE(request_id, attempt),
        experiment_id VARCHAR NOT NULL REFERENCES experiments(experiment_id),
        uses_test BOOLEAN NOT NULL
    );
    INSERT INTO attempts_v3 SELECT *, {_LEGACY_ID}, {_LEGACY_TEST} FROM runs;
    DROP TABLE runs;
    ALTER TABLE attempts_v3 RENAME TO runs;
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
            # Read old stores without changing signed plans or requiring a writable database.
            catalog = db.execute("SELECT current_database()").fetchone()[0].replace('"', '""')
            attempts = ", 1 AS attempt, NULL::VARCHAR AS retry_of" if version == 1 else ""
            db.execute(
                f"CREATE TEMP VIEW runs AS SELECT *{attempts}, {_LEGACY_ID} AS experiment_id, "
                f'{_LEGACY_TEST} AS uses_test FROM "{catalog}".main.runs'
            )
            db.execute("CREATE TEMP VIEW experiments AS " + _LEGACY_EXPERIMENTS)
            return
        for index in range(version, len(_MIGRATIONS)):
            db.execute(_MIGRATIONS[index])
            db.execute("UPDATE store_info SET version = ?", [index + 1])
        if not tables:
            # A rejected first reservation must still leave a readable, empty store.
            db.execute("COMMIT")
            db.execute("BEGIN")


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
