"""The `lab` wrapper: run the real CLI, pass its streams through, append one record to the call log."""

import os
import signal
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from lab_calls.record import CallRecord, append_record

ENV_VARS = ("LAB_REAL_CLI", "LAB_CALL_LOG", "LAB_RUN_ID", "LAB_VARIANT")
MISSING_ENV_EXIT = 125
CANNOT_RUN_EXIT = 127
_FORWARDED = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
_CHUNK = 65536


def main() -> None:
    """Entry point of the `lab` shim."""
    sys.exit(run(sys.argv[1:]))


def run(argv: list[str]) -> int:
    """Run the real CLI with `argv` and return the exit code for the wrapper."""
    missing = [name for name in ENV_VARS if not os.environ.get(name)]
    if missing:
        _say(f"{missing[0]} is not set")
        return MISSING_ENV_EXIT
    real, log, run_id, variant = (os.environ[name] for name in ENV_VARS)

    started_at = datetime.now(UTC).isoformat()
    start = time.monotonic()
    try:
        child = subprocess.Popen([real, *argv], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as error:
        _say(f"cannot run {real}: {error.strerror}")
        return CANNOT_RUN_EXIT

    received: list[int] = []

    def forward(signum: int, _frame: object) -> None:
        received.append(signum)
        if child.returncode is None:
            child.send_signal(signum)

    previous = {signum: signal.signal(signum, forward) for signum in _FORWARDED}
    try:
        stdout, stderr = bytearray(), bytearray()
        assert child.stdout is not None and child.stderr is not None
        pumps = [
            threading.Thread(target=_pump, args=(child.stdout.fileno(), sys.stdout.fileno(), stdout)),
            threading.Thread(target=_pump, args=(child.stderr.fileno(), sys.stderr.fileno(), stderr)),
        ]
        for pump in pumps:
            pump.start()
        returncode = child.wait()
        for pump in pumps:
            pump.join()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    duration = time.monotonic() - start
    child.stdout.close()
    child.stderr.close()

    exit_code = 128 - returncode if returncode < 0 else returncode
    record = CallRecord(
        run_id=run_id,
        variant=variant,
        argv=tuple(argv),
        cwd=os.getcwd(),
        started_at=started_at,
        duration_s=round(duration, 6),
        exit_code=exit_code,
        stdout=stdout.decode("utf-8", errors="replace"),
        stderr=stderr.decode("utf-8", errors="replace"),
        signal=received[0] if received else None,
    )
    append_record(Path(log), record)
    return exit_code


def write_shim(directory: Path, python: Path) -> Path:
    """Write an executable `lab` file in `directory` that runs the wrapper with `python`."""
    shim = directory / "lab"
    shim.write_text(f"#!{python}\nfrom lab_calls.wrapper import main\n\nmain()\n")
    shim.chmod(0o755)
    return shim


def _pump(source: int, target: int, copy: bytearray) -> None:
    """
    Copy each chunk from `source` to `target` at once, and keep it in `copy`.

    If `target` is closed, the copy goes on, so the record still has the whole output.
    """
    open_target = True
    while chunk := os.read(source, _CHUNK):
        copy += chunk
        if open_target:
            try:
                _write_all(target, chunk)
            except OSError:
                open_target = False


def _write_all(target: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(target, view) :]


def _say(message: str) -> None:
    print(f"lab call logger: {message}", file=sys.stderr)
