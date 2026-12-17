import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from lab_calls import read_records, write_shim

_FAKE_CLI = Path(__file__).with_name("fake_cli.py")


@pytest.fixture
def shim(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    return write_shim(bin_dir, Path(sys.executable))


@pytest.fixture
def log(tmp_path: Path) -> Path:
    return tmp_path / "calls.jsonl"


@pytest.fixture
def env(tmp_path: Path, log: Path) -> dict[str, str]:
    real = tmp_path / "real-lab"
    real.write_text(f'#!/bin/sh\nexec {sys.executable} {_FAKE_CLI} "$@"\n')
    real.chmod(0o755)
    return {
        **os.environ,
        "LAB_REAL_CLI": str(real),
        "LAB_CALL_LOG": str(log),
        "LAB_RUN_ID": "t-7",
        "LAB_VARIANT": "typer",
    }


def _start(shim: Path, env: dict[str, str], *steps: str) -> subprocess.Popen[str]:
    return subprocess.Popen([str(shim), *steps], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def test_streams_and_exit_code_pass_through(shim: Path, env: dict[str, str]) -> None:
    result = subprocess.run(
        [str(shim), "stdin", "out:done", "err:warned", "exit:3"],
        env=env,
        input="from stdin\n",
        text=True,
        capture_output=True,
    )

    assert (result.stdout, result.stderr, result.returncode) == ("from stdin\ndone\n", "warned\n", 3)


def test_each_call_appends_one_record(shim: Path, env: dict[str, str], log: Path, tmp_path: Path) -> None:
    subprocess.run([str(shim), "out:one", "err:two", "exit:2"], env=env, cwd=tmp_path, capture_output=True)
    subprocess.run([str(shim), "out:three"], env=env, cwd=tmp_path, capture_output=True)

    first, second = read_records(log)

    assert (first.run_id, first.variant, first.argv) == ("t-7", "typer", ("out:one", "err:two", "exit:2"))
    assert (first.stdout, first.stderr, first.exit_code, first.signal) == ("one\n", "two\n", 2, None)
    assert first.cwd == str(tmp_path)
    assert first.duration_s > 0
    assert (second.stdout, second.exit_code) == ("three\n", 0)


def test_output_appears_before_the_child_exits(shim: Path, env: dict[str, str]) -> None:
    process = _start(shim, env, "out:first", "sleep:30")
    try:
        assert process.stdout is not None
        assert process.stdout.readline() == "first\n"
        assert process.poll() is None
    finally:
        process.terminate()
        process.communicate()


def test_missing_env_var_runs_nothing(shim: Path, env: dict[str, str], log: Path, tmp_path: Path) -> None:
    del env["LAB_RUN_ID"]
    marker = tmp_path / "ran"

    result = subprocess.run([str(shim), f"touch:{marker}"], env=env, text=True, capture_output=True)

    assert result.returncode == 125
    assert result.stderr == "lab call logger: LAB_RUN_ID is not set\n"
    assert not marker.exists()
    assert not log.exists()


def test_sigterm_is_forwarded_and_recorded(shim: Path, env: dict[str, str], log: Path) -> None:
    process = _start(shim, env, "out:started", "sleep:30", "out:never")
    assert process.stdout is not None
    process.stdout.readline()

    process.send_signal(signal.SIGTERM)
    stdout, _ = process.communicate(timeout=10)

    assert process.returncode == 143
    assert stdout == ""
    (record,) = read_records(log)
    assert (record.signal, record.exit_code, record.stdout) == (signal.SIGTERM, 143, "started\n")


def test_concurrent_calls_write_whole_lines(shim: Path, env: dict[str, str], log: Path) -> None:
    processes = [_start(shim, env, f"big:{size}") for size in (300_000, 200_000)]
    for process in processes:
        process.communicate(timeout=30)

    sizes = sorted(len(record.stdout) for record in read_records(log))

    assert sizes == [200_001, 300_001]


def test_shim_is_executable(shim: Path) -> None:
    assert shim.name == "lab"
    assert os.access(shim, os.X_OK)
