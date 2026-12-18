"""The rules that the task checks share. A check returns one failure message per broken rule, so empty is a pass."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from lab_backend import Run, TrainConfig

_SECRET = "tracker"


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
        settings: Dotted setting names, such as `optim.lr`, with their expected values. A relative path is resolved
            against `state.workdir`.

    Raises:
        ValueError: A key of `settings` is not a setting of `train launch`.
    """
    defaults = dict(_defaults(TrainConfig))
    unknown = sorted(set(settings) - set(defaults))
    if unknown:
        raise ValueError(f"not a setting of train launch: {', '.join(unknown)}")
    new = state.new_runs
    if len(new) != 1:
        return [f"expected 1 new run, found {len(new)}"]
    actual = dict(_flatten(new[0].config.model_dump(exclude={_SECRET})))
    expected = defaults | {key: _resolve(value, state.workdir) for key, value in settings.items()}
    return [
        f"{key} is {actual[key]!r}, expected {expected[key]!r}"
        for key in sorted(expected)
        if actual[key] != expected[key]
    ]


def _defaults(model: type[BaseModel], prefix: str = "") -> Iterator[tuple[str, object]]:
    """Each setting of `model` with its default, or None for a required one. The tracker section is left out."""
    for name, field in model.model_fields.items():
        if name == _SECRET:
            continue
        if isinstance(field.annotation, type) and issubclass(field.annotation, BaseModel):
            yield from _defaults(field.annotation, f"{prefix}{name}.")
        else:
            yield f"{prefix}{name}", None if field.is_required() else field.get_default(call_default_factory=True)


def _flatten(values: Mapping[str, object], prefix: str = "") -> Iterator[tuple[str, object]]:
    for name, value in values.items():
        if isinstance(value, Mapping):
            yield from _flatten(value, f"{prefix}{name}.")
        else:
            yield f"{prefix}{name}", value


def _resolve(value: object, workdir: Path) -> object:
    return (workdir / value).resolve() if isinstance(value, Path) else value
