from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from lab_backend import (
    BackendError,
    Run,
    RunSummary,
    TrainConfig,
    db_from_env,
    delete_run,
    get_run,
    launch,
    list_runs,
    purge_runs,
    summarize,
    tag_run,
)
from lab_backend.runs import write_runs


def _config(root: str = "data/cifar", project: str = "cifar") -> TrainConfig:
    return TrainConfig.model_validate({"project": project, "data": {"root": root}, "tracker": {"token": "s3cret"}})


def _run(number: int, age_days: float, project: str = "cifar", tags: tuple[str, ...] = ()) -> Run:
    return Run(
        id=f"r-{number:04d}",
        project=project,
        created_at=datetime.now(UTC) - timedelta(days=age_days),
        val_loss=1.0 / number,
        tags=tags,
        config=_config(project=project),
    )


@pytest.fixture
def cifar(workdir: Path) -> Path:
    path = workdir / "data" / "cifar"
    path.mkdir(parents=True)
    return path


def test_db_from_env_reads_lab_db(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_DB", "/tmp/lab.db")

    assert db_from_env() == Path("/tmp/lab.db")


def test_db_from_env_fails_without_lab_db(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LAB_DB", raising=False)

    with pytest.raises(BackendError, match="LAB_DB"):
        db_from_env()


def test_an_operation_on_a_missing_database_fails(db: Path) -> None:
    with pytest.raises(BackendError, match="reset"):
        list_runs(db)


def test_launch_stores_the_resolved_root_and_the_token(db: Path, cifar: Path) -> None:
    write_runs(db, [])

    run = launch(db, _config())

    stored = get_run(db, run.id)
    assert stored is not None
    assert stored == run
    assert stored.config.data.root == cifar
    assert stored.config.tracker.token.get_secret_value() == "s3cret"
    assert (stored.project, stored.val_loss, stored.tags) == ("cifar", None, ())


def test_launch_numbers_runs_after_the_highest_id(db: Path, cifar: Path) -> None:
    write_runs(db, [_run(3, 1), _run(41, 2)])

    first = launch(db, _config())
    second = launch(db, _config())

    assert (first.id, second.id) == ("r-0042", "r-0043")


def test_launch_fails_when_the_root_does_not_exist(db: Path, workdir: Path) -> None:
    write_runs(db, [])

    with pytest.raises(BackendError, match="does not exist"):
        launch(db, _config(root="data/missing"))

    assert list_runs(db) == []


def test_list_runs_gives_newest_first_and_filters_by_project(db: Path) -> None:
    write_runs(db, [_run(1, 3), _run(2, 1), _run(3, 2, project="imagenet")])

    every = [run.id for run in list_runs(db)]
    cifar = [run.id for run in list_runs(db, "cifar")]

    assert every == ["r-0002", "r-0003", "r-0001"]
    assert cifar == ["r-0002", "r-0001"]


def test_get_run_gives_none_for_an_unknown_id(db: Path) -> None:
    write_runs(db, [_run(1, 1)])

    assert get_run(db, "r-9999") is None


def test_tag_run_adds_a_tag_once(db: Path) -> None:
    write_runs(db, [_run(1, 1, tags=("sweep",))])

    tag_run(db, "r-0001", "best")
    run = tag_run(db, "r-0001", "best")

    assert run.tags == ("best", "sweep")
    assert get_run(db, "r-0001") == run


def test_delete_run_removes_only_that_run(db: Path) -> None:
    write_runs(db, [_run(1, 1), _run(2, 1)])

    deleted = delete_run(db, "r-0001")

    assert deleted.id == "r-0001"
    assert [run.id for run in list_runs(db)] == ["r-0002"]


@pytest.mark.parametrize("operation", [lambda db: tag_run(db, "r-9999", "best"), lambda db: delete_run(db, "r-9999")])
def test_an_unknown_run_id_fails(db: Path, operation: Callable[[Path], Run]) -> None:
    write_runs(db, [_run(1, 1)])

    with pytest.raises(BackendError, match="no run"):
        operation(db)


def _purge_fixture(db: Path) -> None:
    old = [_run(number, 30 + number + 0.5) for number in range(1, 6)]
    write_runs(db, [*old, _run(6, 10.5), _run(7, 40.5, project="imagenet")])


def test_purge_keeps_the_newest_old_runs(db: Path) -> None:
    _purge_fixture(db)

    deleted = purge_runs(db, "cifar", older_than_days=30, keep_last=2)

    assert [run.id for run in deleted] == ["r-0003", "r-0004", "r-0005"]
    assert [run.id for run in list_runs(db)] == ["r-0006", "r-0001", "r-0002", "r-0007"]


def test_purge_dry_run_changes_nothing(db: Path) -> None:
    _purge_fixture(db)

    selected = purge_runs(db, "cifar", older_than_days=30, keep_last=2, dry_run=True)

    assert [run.id for run in selected] == ["r-0003", "r-0004", "r-0005"]
    assert len(list_runs(db)) == 7


def test_purge_keeps_everything_when_keep_last_is_larger(db: Path) -> None:
    _purge_fixture(db)

    assert purge_runs(db, "cifar", older_than_days=30, keep_last=10) == []
    assert purge_runs(db, "unknown", older_than_days=0, keep_last=0) == []


@pytest.mark.parametrize(("days", "keep"), [(-1, 3), (30, -1)])
def test_purge_rejects_negative_numbers(db: Path, days: int, keep: int) -> None:
    _purge_fixture(db)

    with pytest.raises(BackendError, match="negative"):
        purge_runs(db, "cifar", older_than_days=days, keep_last=keep)


def test_summarize_counts_whole_days_and_copies_the_rest() -> None:
    run = _run(7, age_days=3.5, tags=("a", "b"))
    now = run.created_at + timedelta(days=3.5)

    assert summarize(run, now) == RunSummary(id="r-0007", project="cifar", age_days=3, val_loss=1 / 7, tags=("a", "b"))
