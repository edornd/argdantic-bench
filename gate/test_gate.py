"""
The M1 gate: each test acts as an agent on one task, against the argdantic variant.

The `lab` fixture resets the backend and runs the variant through the `lab` shim, as in a trial. A test uses only
what `lab` prints to pick its next call. The task check then reads the backend.
"""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from lab_backend import list_runs, reset
from lab_calls import Category, Outcome, classify, read_records, write_shim
from lab_tasks import TASKS, State

_VARIANT = "argdantic"
_REAL_CLI = Path(sys.executable).with_name("lab-argdantic")
_TOKEN = "gate-token"
_UNSET = ("ARGD_FORMAT", "ARGD_DEBUG")
_CALL_TIMEOUT_S = 60


@dataclass(frozen=True)
class Call:
    """What one call of `lab` gave back."""

    exit_code: int
    stdout: str
    stderr: str

    @property
    def data(self) -> Any:
        """Stdout parsed as JSON."""
        return json.loads(self.stdout)


class Lab:
    """A reset backend in `tmp_path`, and the `lab` shim that runs the argdantic variant through the call logger."""

    def __init__(self, tmp_path: Path, run_id: str) -> None:
        self.workdir = tmp_path / "work"
        self._db = tmp_path / "lab.db"
        self._log = tmp_path / "calls.jsonl"
        reset(self._db, self.workdir)
        self._start = tuple(list_runs(self._db))
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        self._shim = write_shim(bin_dir, Path(sys.executable))
        env = {name: value for name, value in os.environ.items() if name not in _UNSET}
        self._env = env | {
            "LAB_DB": str(self._db),
            "LAB_TRACKER_TOKEN": _TOKEN,
            "LAB_REAL_CLI": str(_REAL_CLI),
            "LAB_CALL_LOG": str(self._log),
            "LAB_RUN_ID": run_id,
            "LAB_VARIANT": _VARIANT,
        }

    def __call__(self, *argv: str) -> Call:
        """Run `lab` with `argv` in the workdir, with stdin that is not a TTY."""
        result = subprocess.run(
            [str(self._shim), *argv],
            cwd=self.workdir,
            env=self._env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_CALL_TIMEOUT_S,
        )
        return Call(result.returncode, result.stdout, result.stderr)

    def json(self, *argv: str) -> Call:
        """Run `lab --json` with `argv`."""
        return self("--json", *argv)

    def state(self) -> State:
        """The runs after the reset, the runs now, and the workdir."""
        return State(start=self._start, end=tuple(list_runs(self._db)), workdir=self.workdir)

    def outcomes(self) -> list[Outcome]:
        """The classifier outcome of each call so far."""
        return [classify(record) for record in read_records(self._log)]


@pytest.fixture
def lab(tmp_path: Path, request: pytest.FixtureRequest) -> Lab:
    """A new reset backend and call log for each task."""
    return Lab(tmp_path, request.node.name)


_VALID = Outcome("valid")


def _field_error(call: Call, code: str) -> dict[str, Any]:
    (error,) = [error for error in call.data["field_errors"] if error["code"] == code]
    return error


def test_t1_passes_with_dotted_flags_in_one_call(lab: Lab) -> None:
    call = lab(
        "train",
        "launch",
        "--data.root",
        "data/cifar",
        "--model.arch",
        "vit-b",
        "--no-model.pretrained",
        "--optim.weight-decay",
        "0.05",
        "--schedule.epochs",
        "10",
    )

    assert call.exit_code == 0, call.stderr
    assert lab.outcomes() == [_VALID]
    assert TASKS["T1"].check(lab.state()) == []


def test_t6_passes_by_tagging_the_lowest_loss_run_from_the_json_list(lab: Lab) -> None:
    listed = lab.json("train", "runs", "--project", "cifar")
    assert listed.exit_code == 0, listed.stderr
    best = min((run for run in listed.data if run["val_loss"] is not None), key=lambda run: run["val_loss"])
    tagged = lab("train", "tag", best["id"], "--tag", "best")

    assert tagged.exit_code == 0, tagged.stderr
    assert lab.outcomes() == [_VALID, _VALID]
    assert TASKS["T6"].check(lab.state()) == []


def test_t9_recovers_from_lr_with_the_flag_from_allowed(lab: Lab) -> None:
    task = ("train", "launch", "--data.root", "data/cifar", "--model.arch", "resnet50")
    rejected = lab.json(*task, "--lr", "0.001")
    allowed = _field_error(rejected, "unknown_flag")["allowed"]
    flag = next(flag for flag in allowed if flag.rsplit(".", 1)[-1] == "lr")
    retried = lab(*task, flag, "0.001")

    assert rejected.exit_code == 2
    assert "--optim.lr" in allowed
    assert retried.exit_code == 0, retried.stderr
    assert lab.outcomes() == [Outcome("invalid", (Category.HALLUCINATED_FLAG,)), _VALID]
    assert TASKS["T9"].check(lab.state()) == []


def test_t10_recovers_from_bf16_with_the_value_from_allowed(lab: Lab) -> None:
    task = ("train", "launch", "--data.root", "data/cifar", "--trainer.precision")
    rejected = lab.json(*task, "bf16")
    allowed = _field_error(rejected, "literal_error")["allowed"]
    value = next(value for value in allowed if value.startswith("bf16"))
    retried = lab(*task, value)

    assert rejected.exit_code == 2
    assert "bf16-mixed" in allowed
    assert retried.exit_code == 0, retried.stderr
    assert lab.outcomes() == [Outcome("invalid", (Category.WRONG_TYPE,)), _VALID]
    assert TASKS["T10"].check(lab.state()) == []
