"""Sort a `lab` call into valid, help, failed or invalid, and an invalid call into the README categories."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from lab_calls.record import CallRecord


class Category(StrEnum):
    """The README categories of an invalid invocation, in parse order."""

    WRONG_SUBCOMMAND = "wrong subcommand"
    HALLUCINATED_FLAG = "hallucinated flag"
    MISSING_VALUE = "missing required value"
    WRONG_TYPE = "wrong type"
    OTHER = "other"


_ORDER = list(Category)

Kind = Literal["valid", "help", "failed", "invalid"]


@dataclass(frozen=True)
class Outcome:
    """The result of `classify`. `categories` is empty unless `kind` is "invalid"."""

    kind: Kind
    categories: tuple[Category, ...] = ()

    @property
    def category(self) -> Category | None:
        """The category the metrics count: the first one in parse order."""
        return self.categories[0] if self.categories else None


_HELP_FLAGS = frozenset({"--help", "-h", "--schema"})

_Table = tuple[tuple[Category, re.Pattern[str]], ...]


def classify(record: CallRecord) -> Outcome:
    """Classify one call from its record alone."""
    library = _library(record.variant)
    if _HELP_FLAGS.intersection(record.argv):
        return Outcome("help")
    if record.exit_code == 0:
        return Outcome("valid")
    if record.signal is not None or not library.is_invalid(record):
        return Outcome("failed")
    found = library.categories(record) or {Category.OTHER}
    return Outcome("invalid", tuple(sorted(found, key=_ORDER.index)))


@dataclass(frozen=True)
class _Library:
    is_invalid: Callable[[CallRecord], bool]
    categories: Callable[[CallRecord], set[Category]]


def _library(variant: str) -> _Library:
    name = variant.split("-", 1)[0]
    if name not in _LIBRARIES:
        raise ValueError(f"unknown library {name!r} in variant {variant!r}")
    return _LIBRARIES[name]


def _scan(table: _Table, text: str) -> set[Category]:
    """Return each category whose pattern matches `text`."""
    return {category for category, pattern in table if pattern.search(text)}


def _first(table: _Table, text: str) -> Category | None:
    """Return the category of the first row whose pattern matches `text`."""
    return next((category for category, pattern in table if pattern.search(text)), None)


def _table(*rows: tuple[Category, str]) -> _Table:
    return tuple((category, re.compile(pattern, re.MULTILINE)) for category, pattern in rows)


# argdantic: one category per field error, from the JSON codes or from the human field lines. Any field error that
# no rule names is a wrong type: pydantic gives one code per kind of bad value.

_ARGDANTIC_CODES = {
    "unknown_flag": Category.HALLUCINATED_FLAG,
    "extra_forbidden": Category.HALLUCINATED_FLAG,
    "missing": Category.MISSING_VALUE,
    "missing_value": Category.MISSING_VALUE,
    "unexpected_argument": Category.OTHER,
}

_ARGDANTIC_MESSAGES = _table(
    (Category.HALLUCINATED_FLAG, r"unknown flag|Extra inputs are not permitted"),
    (Category.MISSING_VALUE, r"Field required|a value is required"),
    (Category.OTHER, r"unexpected argument"),
)


def _argdantic_categories(record: CallRecord) -> set[Category]:
    document = _json_error(record.stdout)
    if document is not None:
        if document.get("code") == "COMMAND_NOT_FOUND":
            return {Category.WRONG_SUBCOMMAND}
        codes = [error.get("code") for error in document.get("field_errors", [])]
        return {_ARGDANTIC_CODES.get(code, Category.WRONG_TYPE) for code in codes}
    if "Error (COMMAND_NOT_FOUND)" in record.stderr:
        return {Category.WRONG_SUBCOMMAND}
    field_lines = [line for line in record.stderr.splitlines() if line.startswith("  ")]
    return {_first(_ARGDANTIC_MESSAGES, line) or Category.WRONG_TYPE for line in field_lines}


def _json_error(stdout: str) -> dict | None:
    try:
        document = json.loads(stdout)
    except ValueError:
        return None
    return document if isinstance(document, dict) and "code" in document else None


# Typer: Click prints one error in a box that can wrap a long message, so the rules read the text without the box.

_TYPER = _table(
    (Category.WRONG_SUBCOMMAND, r"No such command|Missing command"),
    (Category.HALLUCINATED_FLAG, r"No such option"),
    (Category.MISSING_VALUE, r"Missing option|Missing argument|requires an argument"),
    (Category.WRONG_TYPE, r"Invalid value"),
    (Category.OTHER, r"unexpected extra argument"),
)

_BOX = re.compile(r"[│╭╮╰╯─]+|\s+")


def _typer_categories(record: CallRecord) -> set[Category]:
    return _scan(_TYPER, _BOX.sub(" ", record.stderr))


# CliApp: argparse errors exit with code 2. A pydantic ValidationError, or a missing subcommand, exits with code 1.
# A failure inside a command is also a traceback with exit code 1, so the bare word "ValidationError" is not enough.

_CLIAPP_INVALID_EXIT_1 = re.compile(r"ValidationError: \d+ validation errors? for|CLI subcommand is required")

_CLIAPP = _table(
    (Category.WRONG_SUBCOMMAND, r"argument \{[^}]*\}: invalid choice|CLI subcommand is required"),
    (Category.HALLUCINATED_FLAG, r"unrecognized arguments:.*(?<!\S)-|\[type=extra_forbidden\b"),
    (Category.MISSING_VALUE, r"the following arguments are required|expected one argument|\[type=missing\b"),
    (Category.WRONG_TYPE, r"argument -[^:]*: invalid|\[type=(?!missing\b|extra_forbidden\b)"),
    (Category.OTHER, r"unrecognized arguments:(?:[ \t]+[^\s-]\S*)+[ \t]*$"),
)


def _cliapp_is_invalid(record: CallRecord) -> bool:
    return record.exit_code == 2 or (record.exit_code == 1 and bool(_CLIAPP_INVALID_EXIT_1.search(record.stderr)))


def _exit_2(record: CallRecord) -> bool:
    return record.exit_code == 2


_LIBRARIES = {
    "argdantic": _Library(_exit_2, _argdantic_categories),
    "typer": _Library(_exit_2, _typer_categories),
    "cliapp": _Library(_cliapp_is_invalid, lambda record: _scan(_CLIAPP, record.stderr)),
}
