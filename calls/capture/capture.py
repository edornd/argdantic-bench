"""
Capture classifier test records from the toy apps.

Run from the repository root: `uv run python calls/capture/capture.py [--argdantic ../argdantic]`.
It builds one venv per library in a temporary directory, runs each case through the `lab` wrapper, and writes
`calls/tests/records/<library>/<case>.json` and `calls/tests/records/versions.json`. Check every expected outcome
by hand before the commit.
"""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from lab_calls import CallRecord, Category, read_records, write_shim

_HERE = Path(__file__).resolve().parent
_RECORDS = _HERE.parent / "tests" / "records"

HF, WT, MV, WS, OT = (
    Category.HALLUCINATED_FLAG,
    Category.WRONG_TYPE,
    Category.MISSING_VALUE,
    Category.WRONG_SUBCOMMAND,
    Category.OTHER,
)


@dataclass(frozen=True)
class Case:
    """One call of a toy app and the outcome a person expects for it."""

    name: str
    argv: tuple[str, ...]
    kind: str
    categories: tuple[Category, ...] = ()


_COMMON = (
    Case("valid", ("run", "--name", "x", "--count", "2"), "valid"),
    Case("help", ("run", "--help"), "help"),
    Case("failed", ("other",), "failed"),
    Case("hallucinated-flag", ("run", "--name", "x", "--colour", "red"), "invalid", (HF,)),
    Case("wrong-type", ("run", "--name", "x", "--count", "many"), "invalid", (WT,)),
    Case("wrong-choice", ("run", "--name", "x", "--mode", "c"), "invalid", (WT,)),
    Case("missing-required", ("run", "--count", "2"), "invalid", (MV,)),
    Case("missing-value", ("run", "--name"), "invalid", (MV,)),
    Case("wrong-subcommand", ("walk", "--name", "x"), "invalid", (WS,)),
    Case("missing-subcommand", (), "invalid", (WS,)),
    Case("extra-positional", ("run", "--name", "x", "extra"), "invalid", (OT,)),
)

_ARGDANTIC_ONLY = (
    Case("three-problems", ("run", "--count", "many", "--colour", "red"), "invalid", (HF, MV, WT)),
    Case("misplaced-global-flag", ("run", "--name", "x", "--json"), "invalid", (HF,)),
)


@dataclass(frozen=True)
class Library:
    """A toy app, the requirement that installs its library, and the case sets it runs."""

    variant: str
    app: str
    requirement: str
    cases: tuple[Case, ...]


def main() -> None:
    """Build the venvs, run every case, and write the records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--argdantic", type=Path, default=Path("../argdantic"), help="argdantic checkout on v2")
    args = parser.parse_args()

    argdantic_json = tuple(
        replace(case, name=f"{case.name}-json", argv=("--json", *case.argv))
        for case in (*_COMMON, *_ARGDANTIC_ONLY)
        if case.name != "misplaced-global-flag"
    )
    libraries = (
        Library("argdantic", "argdantic_app.py", str(args.argdantic.resolve()), (*_COMMON, *_ARGDANTIC_ONLY)),
        Library("argdantic", "argdantic_app.py", str(args.argdantic.resolve()), argdantic_json),
        Library("typer", "typer_app.py", "typer", _COMMON),
        Library("cliapp", "cliapp_app.py", "pydantic-settings", _COMMON),
    )

    shutil.rmtree(_RECORDS, ignore_errors=True)
    versions: dict[str, dict[str, str]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shim = write_shim(_mkdir(work / "bin"), Path(sys.executable))
        for library in libraries:
            venv = work / library.variant
            if not venv.exists():
                subprocess.run(["uv", "venv", "-q", "--python", "3.11", str(venv)], check=True)
                _uv_pip(venv, "install", "-q", library.requirement)
                versions[library.variant] = _freeze(venv)
                if library.variant == "argdantic":
                    versions["argdantic"]["argdantic"] = _git_head(args.argdantic)
            real = work / f"real-{library.variant}"
            python, app = shlex.quote(str(venv / "bin" / "python")), shlex.quote(str(_HERE / library.app))
            real.write_text(f'#!/bin/sh\nexec {python} {app} "$@"\n')
            real.chmod(0o755)
            out_dir = _mkdir(_RECORDS / library.variant)
            for case in library.cases:
                record = _capture(shim, real, library.variant, case, work)
                record = _normalize(record, {str(venv): "<venv>", str(_HERE): "<capture>", str(work): "<work>"})
                expected = {"kind": case.kind, "categories": list(case.categories)}
                payload = {"record": asdict(record), "expected": expected}
                (out_dir / f"{case.name}.json").write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                print(f"{library.variant}/{case.name}: exit {record.exit_code}")
    (_RECORDS / "versions.json").write_text(json.dumps(versions, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _capture(shim: Path, real: Path, variant: str, case: Case, work: Path) -> CallRecord:
    log = work / "calls.jsonl"
    log.unlink(missing_ok=True)
    env = {
        **os.environ,
        "LAB_REAL_CLI": str(real),
        "LAB_CALL_LOG": str(log),
        "LAB_RUN_ID": case.name,
        "LAB_VARIANT": variant,
        "COLUMNS": "80",
    }
    for name in ("ARGD_FORMAT", "ARGD_DEBUG", "FORCE_COLOR", "NO_COLOR"):
        env.pop(name, None)
    subprocess.run([str(shim), *case.argv], env=env, cwd=work, stdin=subprocess.DEVNULL, capture_output=True)
    (record,) = read_records(log)
    return record


def _normalize(record: CallRecord, paths: dict[str, str]) -> CallRecord:
    def clean(text: str) -> str:
        for path, label in paths.items():
            text = text.replace(path, label)
        return text

    return replace(
        record,
        cwd="<work>",
        started_at="2026-12-17T00:00:00+00:00",
        duration_s=0.0,
        stdout=clean(record.stdout),
        stderr=clean(record.stderr),
    )


def _uv_pip(venv: Path, *args: str) -> str:
    env = {**os.environ, "VIRTUAL_ENV": str(venv)}
    return subprocess.run(["uv", "pip", *args], env=env, check=True, capture_output=True, text=True).stdout


def _freeze(venv: Path) -> dict[str, str]:
    lines = _uv_pip(venv, "freeze").splitlines()
    pinned = dict(line.split("==", 1) for line in lines if "==" in line)
    pinned["python"] = subprocess.run(
        [str(venv / "bin" / "python"), "-c", "import platform; print(platform.python_version())"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return pinned


def _git_head(checkout: Path) -> str:
    head = ["git", "-C", str(checkout), "describe", "--always", "--dirty"]
    return "git " + subprocess.run(head, check=True, capture_output=True, text=True).stdout.strip()


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


if __name__ == "__main__":
    main()
