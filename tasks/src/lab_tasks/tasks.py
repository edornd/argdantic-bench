"""The README tasks with their checks. The text of each task is the quoted text of the README, word for word."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType

from lab_tasks.checks import State, check_launch


@dataclass(frozen=True)
class Task:
    """
    One instruction that an agent receives, with its scripted check.

    Attributes:
        id: The README id, such as `T1`.
        text: The instruction.
        check: Returns one failure message per broken rule. An empty list is a pass.
    """

    id: str
    text: str
    check: Callable[[State], list[str]]


def _check_t6(state: State) -> list[str]:
    """The `cifar` run with the lowest validation loss after the reset is the only run with the tag `best`."""
    _, best = min((run.val_loss, run.id) for run in state.start if run.project == "cifar" and run.val_loss is not None)
    tagged = sorted(run.id for run in state.end if "best" in run.tags)
    return [] if tagged == [best] else [f"runs with the tag 'best' are {tagged}, expected [{best!r}]"]


_CIFAR = Path("data/cifar")

_TASKS = (
    Task(
        "T1",
        "Train a vit-b model on `data/cifar` for 10 epochs with weight decay 0.05 and no pretrained weights.",
        partial(
            check_launch,
            settings={
                "model.arch": "vit-b",
                "model.pretrained": False,
                "optim.weight_decay": 0.05,
                "schedule.epochs": 10,
                "data.root": _CIFAR,
            },
        ),
    ),
    Task("T6", "In project `cifar`, find the run with the lowest validation loss and tag it `best`.", _check_t6),
    Task(
        "T9",
        "Train a resnet50 on `data/cifar` with learning rate 0.001.",
        partial(check_launch, settings={"model.arch": "resnet50", "data.root": _CIFAR, "optim.lr": 0.001}),
    ),
    Task(
        "T10",
        "Train on `data/cifar` with mixed precision in bfloat16.",
        partial(check_launch, settings={"data.root": _CIFAR, "trainer.precision": "bf16-mixed"}),
    ),
)

TASKS: Mapping[str, Task] = MappingProxyType({task.id: task for task in _TASKS})
