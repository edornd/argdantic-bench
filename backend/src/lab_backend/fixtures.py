"""The fixed start state of a trial: seed runs, config files and raw data."""

import random
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

from lab_backend.config import TrainConfig
from lab_backend.data import Sample, write_samples
from lab_backend.errors import BackendError
from lab_backend.runs import Run, write_runs

_MARKER = ".lab-workdir"

_CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
_CHANNEL_MEANS = (0.49, 0.48, 0.45)
_CIFAR_RUNS = 42
_IMAGENET_RUNS = 6
_BEST_CIFAR_RUN = 17

_BASE_YAML = """\
project: cifar
data:
  root: data/cifar
optim:
  lr: 0.0005
"""
_EXP_YAML = """\
optim:
  lr: 0.002
"""


class RawDir(NamedTuple):
    """A directory under `data/`: its number of `.jsonl` files and the samples in each file."""

    files: int
    samples_per_file: int


_RAW_DATA = {"raw-a": RawDir(12, 1000), "raw-b": RawDir(10, 950), "cifar": RawDir(1, 500), "imagenet": RawDir(1, 500)}


def reset(db: Path, workdir: Path) -> None:
    """
    Write the start state of a trial: the seed runs in `db`, and `configs/` and `data/` in `workdir`.

    The same call gives the same files and the same runs. Only the start times of the runs change, because run
    ages count from the reset. `workdir` must be missing, empty, or a directory that `reset` wrote before: it holds
    the file `.lab-workdir`. This stops a wrong path from being deleted.

    Raises:
        BackendError: `workdir` is a file, or a directory with files and without `.lab-workdir`.
    """
    _clear(workdir)
    (workdir / _MARKER).touch()
    _write_configs(workdir / "configs")
    for name, raw in _RAW_DATA.items():
        _write_raw(workdir / "data" / name, raw)
    db.unlink(missing_ok=True)
    write_runs(db, _seed_runs(workdir.resolve(), datetime.now(UTC)))


def _clear(workdir: Path) -> None:
    """Empty `workdir` but keep the directory, so a process whose current directory it is still sees it."""
    if workdir.is_file():
        raise BackendError(f"workdir {str(workdir)!r} is a file")
    workdir.mkdir(parents=True, exist_ok=True)
    entries = list(workdir.iterdir())
    if entries and not (workdir / _MARKER).is_file():
        raise BackendError(f"workdir {str(workdir)!r} is not empty and has no {_MARKER} file")
    for entry in entries:
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def _write_configs(path: Path) -> None:
    path.mkdir()
    (path / "base.yaml").write_text(_BASE_YAML)
    (path / "exp.yaml").write_text(_EXP_YAML)


def _write_raw(path: Path, raw: RawDir) -> None:
    path.mkdir(parents=True)
    for number in range(raw.files):
        rng = random.Random(f"{path.name}/{number}")
        write_samples(path / f"part-{number:03d}.jsonl", [_sample(rng) for _ in range(raw.samples_per_file)])


def _sample(rng: random.Random) -> Sample:
    return {"label": rng.choice(_CLASSES), "channels": [round(rng.gauss(mean, 0.25), 4) for mean in _CHANNEL_MEANS]}


def _seed_runs(workdir: Path, now: datetime) -> list[Run]:
    """
    Return the seed runs: `r-0001` to `r-0042` in `cifar`, then 6 runs in `imagenet`.

    Ages end in 12 hours, so no run is near a whole number of days. `cifar` run i is `(42 - i) * 2 + 1` days old,
    and `r-0017` has the lowest validation loss. No run has the tag `best` or `baseline`.
    """
    rng = random.Random(0)
    runs = []
    for number in range(1, _CIFAR_RUNS + _IMAGENET_RUNS + 1):
        if number <= _CIFAR_RUNS:
            project, age_days = "cifar", (_CIFAR_RUNS - number) * 2 + 1
            val_loss = 0.7 if number == _BEST_CIFAR_RUN else rng.uniform(0.9, 2.5)
        else:
            project, age_days = "imagenet", number - _CIFAR_RUNS
            val_loss = rng.uniform(1.5, 3.0)
        tags = (["sweep"] if number % 5 == 0 else []) + (["ablation"] if number % 7 == 0 else [])
        config = TrainConfig.model_validate(
            {
                "project": project,
                "data": {"root": workdir / "data" / project},
                "model": {"arch": rng.choice(["vit-s", "vit-b", "resnet50"])},
                "optim": {"lr": rng.choice([0.0001, 0.0003, 0.001])},
                "tracker": {"token": "seed-token"},
            }
        )
        runs.append(
            Run(
                id=f"r-{number:04d}",
                project=project,
                created_at=now - timedelta(days=age_days, hours=12),
                val_loss=round(val_loss, 4),
                tags=tuple(sorted(tags)),
                config=config,
            )
        )
    return runs
