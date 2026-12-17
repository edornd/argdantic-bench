"""One `lab` call as the call log stores it: one JSON line per call."""

import fcntl
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class CallRecord:
    """
    A call of the real CLI through the wrapper.

    `exit_code` is the code the wrapper exits with: the child's code, or 128 plus the signal number when a signal
    ended the child. `signal` is the signal the wrapper received, if any.
    """

    run_id: str
    variant: str
    argv: tuple[str, ...]
    cwd: str
    started_at: str
    duration_s: float
    exit_code: int
    stdout: str
    stderr: str
    signal: int | None

    def to_json(self) -> str:
        """
        One JSON line, without the newline.

        The line is ASCII, so argv or a cwd with bytes that are not UTF-8 (lone surrogates) round-trips.
        """
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, line: str) -> "CallRecord":
        """Build a record back from the output of `to_json`."""
        fields = json.loads(line)
        fields["argv"] = tuple(fields["argv"])
        return cls(**fields)


def append_record(log: Path, record: CallRecord) -> None:
    """Append one line to the log, under an exclusive lock, so that concurrent calls do not mix their lines."""
    with log.open("a", encoding="utf-8") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        try:
            file.write(record.to_json() + "\n")
            file.flush()
        finally:
            fcntl.flock(file, fcntl.LOCK_UN)


def read_records(log: Path) -> list[CallRecord]:
    """Read all the records of the log, in file order."""
    with log.open(encoding="utf-8") as file:
        fcntl.flock(file, fcntl.LOCK_SH)
        try:
            return [CallRecord.from_json(line) for line in file if line.strip()]
        finally:
            fcntl.flock(file, fcntl.LOCK_UN)
