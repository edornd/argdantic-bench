"""The `lab` CLI built with argdantic, on the shared backend."""

import os
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from argdantic import App, Arg, CommandError, Flat

import lab_backend as backend
from lab_backend import (
    BackendError,
    DataConfig,
    ModelConfig,
    OptimConfig,
    Run,
    RunSummary,
    ScheduleConfig,
    TrainConfig,
    TrainerConfig,
)
from lab_backend.config import Section

TOKEN_ENV = "LAB_TRACKER_TOKEN"

lab = App("lab", description="Train models, prepare data and manage runs.")
train = App("train", description="Start training runs and work with their records.")
data = App("data", description="Read and convert raw datasets.")
shards = App("shards", description="Convert raw files into shards.")
admin = App("admin", description="Administrative commands that change or delete records.")
admin_runs = App("runs", description="Delete run records.")

data.add(shards)
admin.add(admin_runs)
lab.add(train)
lab.add(data)
lab.add(admin)


class LaunchConfig(Section):
    """The settings of `train launch`: those of `TrainConfig` without `tracker`, which comes from the environment."""

    project: str = "default"
    data: DataConfig
    model: ModelConfig = ModelConfig()
    optim: OptimConfig = OptimConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    trainer: TrainerConfig = TrainerConfig()


@contextmanager
def backend_call() -> Generator[Path]:
    """Give the database path from `LAB_DB`. A `BackendError` in the block becomes a `CommandError`."""
    try:
        yield backend.db_from_env()
    except BackendError as error:
        raise CommandError("BACKEND_ERROR", str(error)) from error


@train.command
def launch(config: Flat[LaunchConfig]) -> Run:
    """
    Start a training run and write its run record.

    The tracker token comes from the environment variable LAB_TRACKER_TOKEN.
    """
    token = os.environ.get(TOKEN_ENV)
    if not token:
        raise CommandError("TOKEN_MISSING", f"{TOKEN_ENV} is not set")
    settings = TrainConfig.model_validate({**config.model_dump(), "tracker": {"token": token}})
    with backend_call() as db:
        return backend.launch(db, settings)


@train.command(read_only=True)
def runs(project: str | None = None) -> list[RunSummary]:
    """
    List runs, newest first, with project, age, validation loss and tags.

    Args:
        project: list only the runs of this project.
    """
    with backend_call() as db:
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
    with backend_call() as db:
        return backend.tag_run(db, run_id, tag)


def main() -> None:
    """Entry point of the `lab-argdantic` script."""
    lab()
