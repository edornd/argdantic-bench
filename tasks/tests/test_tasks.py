import re
from collections.abc import Callable
from pathlib import Path

import pytest

from lab_backend import Run, tag_run
from lab_tasks import TASKS, State

_README = Path(__file__).parents[2] / "README.md"


# the fixtures give this run the lowest validation loss in cifar
_BEST = "r-0017"


def test_each_task_text_is_the_quoted_text_of_its_readme_entry() -> None:
    readme = " ".join(_README.read_text().split())

    missing = [
        task.id
        for task in TASKS.values()
        if not re.search(rf'\*\*{task.id}\. [^*]+\*\* "{re.escape(task.text)}"', readme)
    ]

    assert missing == []


@pytest.mark.parametrize("task_id", ["T1", "T9", "T10"])
def test_launch_tasks_name_valid_settings_and_fail_without_a_run(task_id: str, state: Callable[[], State]) -> None:
    failures = TASKS[task_id].check(state())

    assert failures == ["expected 1 new run, found 0"]


def test_t6_passes_when_only_the_best_cifar_run_has_the_tag(db: Path, state: Callable[[], State]) -> None:
    tag_run(db, _BEST, "best")

    failures = TASKS["T6"].check(state())

    assert failures == []


def test_t6_fails_when_another_run_has_the_tag_too(db: Path, state: Callable[[], State]) -> None:
    tag_run(db, _BEST, "best")
    tag_run(db, "r-0042", "best")

    failures = TASKS["T6"].check(state())

    assert failures == [f"runs with the tag 'best' are ['{_BEST}', 'r-0042'], expected ['{_BEST}']"]


def test_t6_fails_when_a_wrong_run_has_the_tag(db: Path, state: Callable[[], State]) -> None:
    tag_run(db, "r-0042", "best")

    failures = TASKS["T6"].check(state())

    assert failures == [f"runs with the tag 'best' are ['r-0042'], expected ['{_BEST}']"]


def test_t9_passes_on_the_launch_the_task_asks_for(state: Callable[[], State], start_run: Callable[..., Run]) -> None:
    start_run(model={"arch": "resnet50"}, optim={"lr": 0.001})

    failures = TASKS["T9"].check(state())

    assert failures == []
