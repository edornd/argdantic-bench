"""
The `lab` wrapper: run the real CLI, pass its streams through, append one record to the call log.

The call differs from a direct call in three known ways. The child never has a TTY on stdout or stderr. When the
reader of stdout goes away, the child runs to its end, and the record keeps the whole output. A signal sent to the
whole process group reaches the child twice: directly and through the wrapper.
"""

import errno
import os
import select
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

    child: subprocess.Popen[bytes] | None = None
    pending: list[int] = []
    forwarded: list[int] = []

    def on_signal(signum: int, _frame: object) -> None:
        if child is None:
            pending.append(signum)
        elif child.poll() is None:
            forwarded.append(signum)
            child.send_signal(signum)

    # The handlers stay in place from before the child starts until the record is written, so a signal in either
    # window cannot kill the wrapper and lose the record.
    previous = {signum: signal.signal(signum, on_signal) for signum in _FORWARDED}
    try:
        started_at = datetime.now(UTC).isoformat()
        start = time.monotonic()
        try:
            child = subprocess.Popen([real, *argv], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as error:
            _say(f"cannot run {real}: {error.strerror}")
            return CANNOT_RUN_EXIT
        for signum in pending:
            on_signal(signum, None)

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
            signal=forwarded[0] if forwarded else None,
        )
        append_record(Path(log), record)
        return exit_code
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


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
    # The main thread must get the forwarded signals, not this thread.
    signal.pthread_sigmask(signal.SIG_BLOCK, _FORWARDED)
    open_target = True
    while chunk := os.read(source, _CHUNK):
        copy += chunk
        if open_target:
            try:
                _write_all(target, chunk)
            except OSError as error:
                if error.errno not in (errno.EPIPE, errno.EBADF):
                    raise
                open_target = False


def _write_all(target: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        try:
            view = view[os.write(target, view) :]
        except BlockingIOError:
            select.select([], [target], [])


def _say(message: str) -> None:
    print(f"lab call logger: {message}", file=sys.stderr)
