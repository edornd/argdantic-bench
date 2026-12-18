import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from lab_argdantic.cli import LaunchConfig, lab
from lab_backend import TrainConfig, get_run, list_runs, reset

TOKEN = "tracker-s3cret"

Call = Callable[..., tuple[int, Any, str]]


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """The database of a reset backend."""
    return tmp_path / "lab.db"


@pytest.fixture
def workdir(tmp_path: Path, db: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A reset backend: the fixtures in the current directory, `LAB_DB` and `LAB_TRACKER_TOKEN` set."""
    path = tmp_path / "work"
    reset(db, path)
    monkeypatch.chdir(path)
    monkeypatch.setenv("LAB_DB", str(db))
    monkeypatch.setenv("LAB_TRACKER_TOKEN", TOKEN)
    return path


@pytest.fixture
def call(workdir: Path, capsys: pytest.CaptureFixture[str]) -> Call:
    """Run `lab --json <argv>` in-process. Return the exit code, the parsed stdout and the raw stdout."""

    def run(*argv: str) -> tuple[int, Any, str]:
        capsys.readouterr()
        with pytest.raises(SystemExit) as exit_info:
            lab(["--json", *argv])
        out = capsys.readouterr().out
        return int(exit_info.value.code or 0), json.loads(out) if out.strip() else None, out

    return run


def test_the_script_is_installed() -> None:
    script = Path(sys.executable).parent / "lab-argdantic"

    result = subprocess.run([script, "--help"], capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr
    assert "usage: lab" in result.stdout


def test_launch_config_has_the_train_settings_without_the_tracker() -> None:
    assert LaunchConfig.model_fields.keys() == TrainConfig.model_fields.keys() - {"tracker"}
    for name, field in LaunchConfig.model_fields.items():
        assert field.annotation == TrainConfig.model_fields[name].annotation
        assert field.default == TrainConfig.model_fields[name].default


def test_launch_writes_one_run_with_the_flag_values(call: Call, db: Path, workdir: Path) -> None:
    before = {run.id for run in list_runs(db)}

    code, result, out = call(
        "train", "launch", "--data.root", "data/cifar", "--model.arch", "vit-b", "--no-model.pretrained",
        "--optim.weight-decay", "0.05", "--schedule.epochs", "10",
    )  # fmt: skip

    assert code == 0
    new = [run for run in list_runs(db) if run.id not in before]
    assert [run.id for run in new] == [result["id"]]
    config = new[0].config
    assert config.data.root == workdir / "data" / "cifar"
    assert (config.model.arch, config.model.pretrained) == ("vit-b", False)
    assert (config.optim.weight_decay, config.schedule.epochs) == (0.05, 10)
    assert config.tracker.token.get_secret_value() == TOKEN
    assert TOKEN not in out


def test_launch_without_the_token_fails(call: Call, db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LAB_TRACKER_TOKEN")
    count = len(list_runs(db))

    code, result, _ = call("train", "launch", "--data.root", "data/cifar")

    assert code == 1
    assert result["code"] == "TOKEN_MISSING"
    assert len(list_runs(db)) == count


def test_runs_lists_the_summaries_of_one_project(call: Call, db: Path) -> None:
    code, result, _ = call("train", "runs", "--project", "cifar")

    assert code == 0
    runs = list_runs(db, "cifar")
    assert [row["id"] for row in result] == [run.id for run in runs]
    assert set(result[0]) == {"id", "project", "age_days", "val_loss", "tags"}
    assert {row["project"] for row in result} == {"cifar"}


def test_tag_adds_a_tag(call: Call, db: Path) -> None:
    code, result, _ = call("train", "tag", "r-0042", "--tag", "best")

    assert code == 0
    assert "best" in result["tags"]
    run = get_run(db, "r-0042")
    assert run is not None and "best" in run.tags


def test_a_backend_error_exits_1(call: Call) -> None:
    code, result, _ = call("train", "tag", "r-9999", "--tag", "best")

    assert code == 1
    assert result["code"] == "BACKEND_ERROR"
    assert "r-9999" in result["message"]
