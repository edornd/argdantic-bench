"""Shared backend of the `lab` CLI variants."""

from lab_backend.config import (
    DataConfig,
    ModelConfig,
    OptimConfig,
    ScheduleConfig,
    Section,
    TrackerConfig,
    TrainConfig,
    TrainerConfig,
)
from lab_backend.data import DatasetStats, Shard, ShardFormat, convert_shards, dataset_stats, read_shards
from lab_backend.errors import BackendError
from lab_backend.fixtures import reset
from lab_backend.runs import (
    Run,
    RunSummary,
    db_from_env,
    delete_run,
    get_run,
    launch,
    list_runs,
    purge_runs,
    summarize,
    tag_run,
)

__all__ = [
    "BackendError",
    "DataConfig",
    "DatasetStats",
    "ModelConfig",
    "OptimConfig",
    "Run",
    "RunSummary",
    "ScheduleConfig",
    "Section",
    "Shard",
    "ShardFormat",
    "TrackerConfig",
    "TrainConfig",
    "TrainerConfig",
    "convert_shards",
    "dataset_stats",
    "db_from_env",
    "delete_run",
    "get_run",
    "launch",
    "list_runs",
    "purge_runs",
    "read_shards",
    "reset",
    "summarize",
    "tag_run",
]
