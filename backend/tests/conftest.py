from pathlib import Path

import pytest

from lab_backend import reset


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty directory that is also the current directory."""
    path = tmp_path / "work"
    path.mkdir()
    monkeypatch.chdir(path)
    return path


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """The path of a database that does not exist yet."""
    return tmp_path / "lab.db"


@pytest.fixture
def lab(db: Path, workdir: Path) -> Path:
    """A reset backend: `db` holds the seed runs, and the current directory holds the fixtures."""
    reset(db, workdir)
    return workdir
