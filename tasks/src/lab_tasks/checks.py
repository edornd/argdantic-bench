"""The rules that the task checks share. A check returns one failure message per broken rule, so empty is a pass."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from lab_backend import Run, TrainConfig

_TRACKER = "tracker"


@dataclass(frozen=True)
class State:
    """
    What a check reads at the end of a task.

    Attributes:
        start: The runs right after the reset.
        end: The runs after the last call.
        workdir: The working directory of the task.
    """

    start: tuple[Run, ...]
    end: tuple[Run, ...]
    workdir: Path

    @property
    def new_runs(self) -> list[Run]:
        """The runs in `end` that are not in `start`."""
        old = {run.id for run in self.start}
        return [run for run in self.end if run.id not in old]


def check_launch(state: State, settings: Mapping[str, object]) -> list[str]:
    """
    Check the README rules for a launch: one new run, `settings` as given, and every other setting at its default.

    Args:
        state: The state at the end of the task.
        settings: Dotted setting names, such as `optim.lr`, with their expected values. They must include the
            required settings. A relative path is resolved against `state.workdir`.

    Raises:
        ValueError: `settings` has a key that is not a setting of `train launch`, or misses a required setting.
    """
    expected = _expected(settings, state.workdir)
    new = state.new_runs
    if len(new) != 1:
        return [f"expected 1 new run, found {len(new)}"]
    actual = dict(_flatten(new[0].config.model_dump(exclude={_TRACKER})))
    return [
        f"{key} is {actual[key]!r}, expected {expected[key]!r}"
        for key in sorted(expected)
        if actual[key] != expected[key]
    ]


def _expected(settings: Mapping[str, object], workdir: Path) -> dict[str, object]:
    """The settings of a launch with `settings`: the backend fills in the defaults, so they never drift from it."""
    tracker = sorted(key for key in settings if key.split(".")[0] == _TRACKER)
    if tracker:
        raise ValueError(f"not a setting of train launch: {', '.join(tracker)}")
    nested: dict[str, Any] = {_TRACKER: {"token": "unchecked"}}
    for key, value in settings.items():
        *sections, name = key.split(".")
        section = nested
        for part in sections:
            section = section.setdefault(part, {})
        section[name] = (workdir / value).resolve() if isinstance(value, Path) else value
    try:
        config = TrainConfig.model_validate(nested)
    except ValidationError as error:
        raise ValueError(f"not valid settings of train launch: {error}") from error
    return dict(_flatten(config.model_dump(exclude={_TRACKER})))


def _flatten(values: Mapping[str, object], prefix: str = "") -> Iterator[tuple[str, object]]:
    for name, value in values.items():
        if isinstance(value, Mapping):
            yield from _flatten(value, f"{prefix}{name}.")
        else:
            yield f"{prefix}{name}", value
