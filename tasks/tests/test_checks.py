from collections.abc import Callable
from pathlib import Path

import pytest

from lab_backend import Run
from lab_tasks import State, check_launch

_SETTINGS = {"data.root": Path("data/cifar"), "optim.lr": 0.001}


def test_launch_check_passes_on_the_named_settings_and_defaults(
    state: Callable[[], State], start_run: Callable[..., Run]
) -> None:
    start_run(optim={"lr": 0.001})

    failures = check_launch(state(), _SETTINGS)

    assert failures == []


def test_launch_check_fails_without_a_new_run(state: Callable[[], State]) -> None:
    failures = check_launch(state(), _SETTINGS)

    assert failures == ["expected 1 new run, found 0"]


def test_launch_check_fails_on_two_new_runs(state: Callable[[], State], start_run: Callable[..., Run]) -> None:
    start_run(optim={"lr": 0.001})
    start_run(optim={"lr": 0.001})

    failures = check_launch(state(), _SETTINGS)

    assert failures == ["expected 1 new run, found 2"]


def test_launch_check_names_a_wrong_named_setting(state: Callable[[], State], start_run: Callable[..., Run]) -> None:
    start_run(optim={"lr": 0.01})

    failures = check_launch(state(), _SETTINGS)

    assert failures == ["optim.lr is 0.01, expected 0.001"]


def test_launch_check_names_a_setting_the_task_does_not_name(
    state: Callable[[], State], start_run: Callable[..., Run]
) -> None:
    start_run(optim={"lr": 0.001}, trainer={"gpus": 4})

    failures = check_launch(state(), _SETTINGS)

    assert failures == ["trainer.gpus is 4, expected 1"]


def test_launch_check_compares_paths_after_resolving_them(
    state: Callable[[], State], start_run: Callable[..., Run], workdir: Path
) -> None:
    start_run(data={"root": workdir / "data" / "imagenet"}, optim={"lr": 0.001})

    failures = check_launch(state(), _SETTINGS)

    assert failures == [
        f"data.root is {(workdir / 'data' / 'imagenet').resolve()!r}, expected "
        f"{(workdir / 'data' / 'cifar').resolve()!r}"
    ]


def test_launch_check_rejects_a_key_that_is_not_a_setting(state: Callable[[], State]) -> None:
    with pytest.raises(ValueError, match=r"optim\.learning_rate"):
        check_launch(state(), {"optim.learning_rate": 0.001})


def test_launch_check_does_not_take_the_tracker_token(state: Callable[[], State]) -> None:
    with pytest.raises(ValueError, match=r"tracker\.token"):
        check_launch(state(), {"tracker.token": "t"})


def test_launch_check_rejects_settings_without_a_required_setting(state: Callable[[], State]) -> None:
    with pytest.raises(ValueError, match=r"\ndata\n"):
        check_launch(state(), {"optim.lr": 0.001})
