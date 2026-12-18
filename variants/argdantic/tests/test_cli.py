import ast
import json
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import lab_argdantic
from lab_argdantic.cli import LaunchConfig, lab
from lab_backend import TrainConfig, get_run, list_runs, purge_runs, read_shards, reset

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


def test_the_script_is_installed(workdir: Path) -> None:
    script = Path(sys.executable).parent / "lab-argdantic"

    result = subprocess.run([script, "--json", "train", "runs"], capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr
    assert len(json.loads(result.stdout)) == 48


def test_the_package_imports_only_argdantic_pydantic_and_the_backend() -> None:
    package = Path(lab_argdantic.__file__).parent
    roots = set()
    for path in package.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                roots.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                roots.add(node.module)

    assert {name for name in roots if name.split(".")[0] not in sys.stdlib_module_names} == {
        "argdantic",
        "lab_backend",
        "pydantic",
    }


def test_launch_config_has_the_train_settings_without_the_tracker() -> None:
    assert LaunchConfig.model_fields.keys() == TrainConfig.model_fields.keys() - {"tracker"}
    for name, field in LaunchConfig.model_fields.items():
        assert field.annotation == TrainConfig.model_fields[name].annotation
        assert field.default == TrainConfig.model_fields[name].default
        assert field.description == TrainConfig.model_fields[name].description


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


@pytest.mark.parametrize("token", [None, ""])
def test_launch_without_the_token_fails(
    call: Call, db: Path, monkeypatch: pytest.MonkeyPatch, token: str | None
) -> None:
    if token is None:
        monkeypatch.delenv("LAB_TRACKER_TOKEN")
    else:
        monkeypatch.setenv("LAB_TRACKER_TOKEN", token)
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
    assert [row["val_loss"] for row in result] == [run.val_loss for run in runs]
    now = datetime.now(UTC)
    assert [row["age_days"] for row in result] == [(now - run.created_at).days for run in runs]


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


def test_stats_counts_the_samples_of_a_directory(call: Call, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LAB_DB")  # the data commands do not use the database

    code, result, _ = call("data", "stats", "data/raw-a")

    assert code == 0
    assert result["samples"] == 12 * 1000
    assert sum(result["class_counts"].values()) == result["samples"]
    assert len(result["channel_mean"]) == len(result["channel_std"]) == 3


def test_convert_writes_the_shards_it_lists(call: Call, workdir: Path) -> None:
    code, result, _ = call(
        "data", "shards", "convert", "data/raw-a", "data/raw-b", "--out", "shards/ab",
        "--format", "webdataset", "--shard-size", "5000",
    )  # fmt: skip

    assert code == 0
    shards = read_shards(workdir / "shards" / "ab")
    assert [(row["path"], row["samples"], row["size_bytes"]) for row in result] == [
        (str(shard.path), shard.samples, shard.size_bytes) for shard in shards
    ]
    assert {row["format"] for row in result} == {"webdataset"}
    assert [shard.samples for shard in shards] == [5000, 5000, 5000, 5000, 1500]


def test_delete_removes_only_that_run(call: Call, db: Path) -> None:
    others = [run for run in list_runs(db) if run.id != "r-0042"]

    code, result, _ = call("admin", "runs", "delete", "r-0042")

    assert code == 0
    assert result["id"] == "r-0042"
    assert list_runs(db) == others


def test_purge_deletes_the_runs_a_dry_run_names(call: Call, db: Path) -> None:
    selected = [run.id for run in purge_runs(db, "cifar", 30, 3, dry_run=True)]
    kept = [run for run in list_runs(db) if run.id not in selected]

    code, result, _ = call(
        "admin", "runs", "purge", "--project", "cifar", "--older-than-days", "30", "--keep-last", "3"
    )

    assert code == 0
    assert selected and [row["id"] for row in result] == selected
    assert list_runs(db) == kept
