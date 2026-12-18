"""Training runs in the sqlite database."""

import json
import os
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from lab_backend.config import TrainConfig
from lab_backend.errors import BackendError

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    created_at TEXT NOT NULL,
    val_loss REAL,
    tags TEXT NOT NULL,
    config TEXT NOT NULL
)
"""
_COLUMNS = "id, project, created_at, val_loss, tags, config"
_INSERT = f"INSERT INTO runs ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?)"


@dataclass(frozen=True)
class Run:
    """
    One run record.

    Attributes:
        id: The run id, such as `r-0042`.
        project: The project of the run.
        created_at: The start time, in UTC.
        val_loss: The validation loss, or `None` for a run without a result.
        tags: The tags, sorted.
        config: The resolved settings of the run.
    """

    id: str
    project: str
    created_at: datetime
    val_loss: float | None
    tags: tuple[str, ...]
    config: TrainConfig


@dataclass(frozen=True)
class RunSummary:
    """
    The short form of a run, for a list of runs. It leaves out the settings.

    Attributes:
        id: The run id, such as `r-0042`.
        project: The project of the run.
        age_days: The whole days since the start of the run.
        val_loss: The validation loss, or `None` for a run without a result.
        tags: The tags, sorted.
    """

    id: str
    project: str
    age_days: int
    val_loss: float | None
    tags: tuple[str, ...]


def summarize(run: Run, now: datetime) -> RunSummary:
    """Return the short form of a run. A list of runs uses one `now` for all of them."""
    return RunSummary(
        id=run.id,
        project=run.project,
        age_days=(now - run.created_at).days,
        val_loss=run.val_loss,
        tags=run.tags,
    )


def db_from_env() -> Path:
    """
    Return the database path from the env var `LAB_DB`.

    Raises:
        BackendError: `LAB_DB` is not set.
    """
    value = os.environ.get("LAB_DB")
    if not value:
        raise BackendError("LAB_DB is not set")
    return Path(value)


def write_runs(db: Path, runs: list[Run]) -> None:
    """Insert runs as they are, and create the database if it does not exist. Reset uses it for the seed runs."""
    with _connect(db, create=True) as conn:
        conn.executemany(_INSERT, [_to_row(run) for run in runs])


def launch(db: Path, config: TrainConfig) -> Run:
    """
    Start a run and write its record.

    The record stores `data.root` resolved against the current directory. Training is fake, so the run has no
    validation loss.

    Raises:
        BackendError: `data.root` does not exist.
    """
    root = config.data.root.resolve()
    if not root.exists():
        raise BackendError(f"data root {str(root)!r} does not exist")
    config = config.model_copy(update={"data": config.data.model_copy(update={"root": root})})
    with _connect(db) as conn:
        numbers = [int(run_id.removeprefix("r-")) for (run_id,) in conn.execute("SELECT id FROM runs")]
        run = Run(
            id=f"r-{max(numbers, default=0) + 1:04d}",
            project=config.project,
            created_at=datetime.now(UTC),
            val_loss=None,
            tags=(),
            config=config,
        )
        conn.execute(_INSERT, _to_row(run))
    return run


def list_runs(db: Path, project: str | None = None) -> list[Run]:
    """Return the runs, newest first, of one project or of all projects."""
    with _connect(db) as conn:
        return _select(conn, project)


def get_run(db: Path, run_id: str) -> Run | None:
    """Return one run, or `None` if no run has this id."""
    with _connect(db) as conn:
        return _find(conn, run_id)


def tag_run(db: Path, run_id: str, tag: str) -> Run:
    """
    Add a tag to a run and return the run. A tag that the run has already is not an error.

    Raises:
        BackendError: No run has this id.
    """
    with _connect(db) as conn:
        run = _require_run(conn, run_id)
        tags = tuple(sorted({*run.tags, tag}))
        conn.execute("UPDATE runs SET tags = ? WHERE id = ?", (json.dumps(tags), run_id))
    return replace(run, tags=tags)


def delete_run(db: Path, run_id: str) -> Run:
    """
    Delete one run and return it.

    Raises:
        BackendError: No run has this id.
    """
    with _connect(db) as conn:
        run = _require_run(conn, run_id)
        conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
    return run


def purge_runs(db: Path, project: str, older_than_days: int, keep_last: int, dry_run: bool = False) -> list[Run]:
    """
    Delete the runs of a project older than a number of days, except the newest `keep_last` of them.

    Returns:
        The deleted runs, newest first. With `dry_run`, the runs that a purge would delete, and nothing changes.

    Raises:
        BackendError: `older_than_days` or `keep_last` is negative.
    """
    if older_than_days < 0 or keep_last < 0:
        raise BackendError("older_than_days and keep_last must not be negative")
    cutoff = datetime.now(UTC) - timedelta(days=older_than_days)
    with _connect(db) as conn:
        selected = [run for run in _select(conn, project) if run.created_at < cutoff][keep_last:]
        if not dry_run:
            conn.executemany("DELETE FROM runs WHERE id = ?", [(run.id,) for run in selected])
    return selected


@contextmanager
def _connect(db: Path, create: bool = False) -> Generator[sqlite3.Connection]:
    """
    Open the database for one write transaction, which commits at the end of the block.

    The transaction takes the write lock at the start, so two processes cannot read the same state and then both
    write. Without `create`, a missing database is a `BackendError`. A sqlite error becomes a `BackendError`.
    """
    if not create and not db.exists():
        raise BackendError(f"no database at {str(db)!r}; reset the backend first")
    try:
        conn = sqlite3.connect(db, timeout=10)
        try:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(_SCHEMA)
                yield conn
        finally:
            conn.close()
    except sqlite3.Error as error:
        raise BackendError(f"database {str(db)!r}: {error}") from error


def _select(conn: sqlite3.Connection, project: str | None) -> list[Run]:
    where, params = ("", ()) if project is None else (" WHERE project = ?", (project,))
    rows = conn.execute(f"SELECT {_COLUMNS} FROM runs{where} ORDER BY created_at DESC, id DESC", params)
    return [_from_row(row) for row in rows]


def _find(conn: sqlite3.Connection, run_id: str) -> Run | None:
    row = conn.execute(f"SELECT {_COLUMNS} FROM runs WHERE id = ?", (run_id,)).fetchone()
    return None if row is None else _from_row(row)


def _require_run(conn: sqlite3.Connection, run_id: str) -> Run:
    run = _find(conn, run_id)
    if run is None:
        raise BackendError(f"no run with id {run_id!r}")
    return run


def _to_row(run: Run) -> tuple[str, str, str, float | None, str, str]:
    config = run.config.model_dump(mode="json")
    config["tracker"]["token"] = run.config.tracker.token.get_secret_value()
    return (
        run.id,
        run.project,
        run.created_at.isoformat(),
        run.val_loss,
        json.dumps(sorted(run.tags)),
        json.dumps(config),
    )


def _from_row(row: tuple[str, str, str, float | None, str, str]) -> Run:
    run_id, project, created_at, val_loss, tags, config = row
    return Run(
        id=run_id,
        project=project,
        created_at=datetime.fromisoformat(created_at),
        val_loss=val_loss,
        tags=tuple(json.loads(tags)),
        config=TrainConfig.model_validate_json(config),
    )
