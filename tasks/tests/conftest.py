from collections.abc import Callable
from pathlib import Path

import pytest

from lab_backend import Run, TrainConfig, launch, list_runs, reset
from lab_tasks import State


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A reset workdir that is also the current directory, so the backend resolves `data.root` against it."""
    path = tmp_path / "work"
    reset(tmp_path / "lab.db", path)
    monkeypatch.chdir(path)
    return path


@pytest.fixture
def db(tmp_path: Path, workdir: Path) -> Path:
    """The database of the reset in `workdir`."""
    return tmp_path / "lab.db"


@pytest.fixture
def start(db: Path) -> tuple[Run, ...]:
    """The runs right after the reset."""
    return tuple(list_runs(db))


@pytest.fixture
def state(db: Path, workdir: Path, start: tuple[Run, ...]) -> Callable[[], State]:
    """Read the state now, against the start runs of the reset."""
    return lambda: State(start=start, end=tuple(list_runs(db)), workdir=workdir)


@pytest.fixture
def start_run(db: Path) -> Callable[..., Run]:
    """Launch a run from sections as dicts, such as `optim={"lr": 0.1}`. `data.root` is `data/cifar` by default."""

    def launch_run(**sections: dict[str, object]) -> Run:
        sections.setdefault("data", {"root": "data/cifar"})
        return launch(db, TrainConfig.model_validate({**sections, "tracker": {"token": "t"}}))

    return launch_run
