"""The `lab` CLI built with argdantic, on the shared backend."""

import os
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from argdantic import App, Arg, CommandError, Flat
from pydantic import Field

import lab_backend as backend
from lab_backend import (
    BackendError,
    DataConfig,
    DatasetStats,
    ModelConfig,
    OptimConfig,
    Run,
    RunSummary,
    ScheduleConfig,
    Section,
    Shard,
    ShardFormat,
    TrainConfig,
    TrainerConfig,
)

TOKEN_ENV = "LAB_TRACKER_TOKEN"

lab = App("lab", description="Train models, prepare data and manage runs.")
train = App("train", description="Start training runs and work with their records.")
data = App("data", description="Read and convert raw datasets.")
shards = App("shards", description="Convert raw files into shards.")
admin = App("admin", description="Delete run records.")
admin_runs = App("runs", description="Delete run records.")

data.add(shards)
admin.add(admin_runs)
lab.add(train)
lab.add(data)
lab.add(admin)


class LaunchConfig(Section):
    """The settings of `train launch`: those of `TrainConfig` without `tracker`, which comes from the environment."""

    project: str = Field("default", description="project of the run")
    data: DataConfig
    model: ModelConfig = ModelConfig()
    optim: OptimConfig = OptimConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    trainer: TrainerConfig = TrainerConfig()


@contextmanager
def backend_errors() -> Generator[None]:
    """Turn a `BackendError` in the block into a `CommandError`, which exits 1."""
    try:
        yield
    except BackendError as error:
        raise CommandError("BACKEND_ERROR", str(error)) from error


@contextmanager
def backend_db() -> Generator[Path]:
    """Give the database path from `LAB_DB`, with the error mapping of `backend_errors`."""
    with backend_errors():
        yield backend.db_from_env()


@train.command
def launch(config: Flat[LaunchConfig]) -> Run:
    """Start a training run and write its run record. The tracker token comes from the env var LAB_TRACKER_TOKEN."""
    token = os.environ.get(TOKEN_ENV)
    if not token:
        raise CommandError("TOKEN_MISSING", f"{TOKEN_ENV} is not set")
    settings = TrainConfig.model_validate({**config.model_dump(), "tracker": {"token": token}})
    with backend_db() as db:
        return backend.launch(db, settings)


@train.command(read_only=True)
def runs(project: str | None = None) -> list[RunSummary]:
    """
    List runs, newest first, with project, age, validation loss and tags.

    Args:
        project: list only the runs of this project.
    """
    with backend_db() as db:
        now = datetime.now(UTC)
        return [backend.summarize(run, now) for run in backend.list_runs(db, project)]


@train.command(idempotent=True)
def tag(run_id: Arg[str], tag: str) -> Run:
    """
    Add a tag to a run.

    Args:
        run_id: the id of the run, such as r-0042.
        tag: the tag to add.
    """
    with backend_db() as db:
        return backend.tag_run(db, run_id, tag)


@data.command(read_only=True)
def stats(sources: Arg[list[Path]]) -> DatasetStats:
    """
    Count the samples per class and compute the mean and standard deviation of each channel.

    Args:
        sources: raw files of JSON lines, or directories of `*.jsonl` files.
    """
    with backend_errors():
        return backend.dataset_stats(sources)


@shards.command
def convert(
    sources: Arg[list[Path]],
    out: Path,
    format: ShardFormat = "parquet",
    shard_size: int = 10000,
) -> list[Shard]:
    """
    Convert raw files into shards, and list the shards written.

    Args:
        sources: raw files of JSON lines, or directories of `*.jsonl` files.
        out: the output directory. It must be missing or empty.
        format: the shard format.
        shard_size: the number of samples in each shard. The last shard can be smaller.
    """
    with backend_errors():
        return backend.convert_shards(sources, out, format, shard_size)


@admin_runs.command(destructive=True)
def delete(run_id: Arg[str]) -> Run:
    """
    Delete one run record.

    Args:
        run_id: the id of the run, such as r-0042.
    """
    with backend_db() as db:
        return backend.delete_run(db, run_id)


@admin_runs.command(destructive=True)
def purge(project: str, older_than_days: int, keep_last: int) -> list[Run]:
    """
    Delete the runs of a project older than a number of days, except the newest of them, and list the deleted runs.

    Args:
        project: the project whose runs are deleted.
        older_than_days: delete only runs older than this number of days.
        keep_last: keep this number of the newest runs among the old ones.
    """
    with backend_db() as db:
        return backend.purge_runs(db, project, older_than_days, keep_last)


def main() -> None:
    """Entry point of the `lab-argdantic` script."""
    lab()
