from pathlib import Path

import pytest
import yaml

from lab_backend import BackendError, Run, convert_shards, dataset_stats, list_runs, purge_runs, reset


def _files(workdir: Path) -> dict[str, bytes]:
    return {str(path.relative_to(workdir)): path.read_bytes() for path in sorted(workdir.rglob("*")) if path.is_file()}


def _without_time(run: Run) -> tuple[object, ...]:
    return (run.id, run.project, run.val_loss, run.tags, run.config)


def test_reset_twice_gives_the_same_state(db: Path, lab: Path) -> None:
    files = _files(lab)
    runs = [_without_time(run) for run in list_runs(db)]
    (lab / "configs" / "extra.yaml").write_text("x: 1\n")

    reset(db, lab)

    assert _files(lab) == files
    assert Path("configs/base.yaml").is_file()
    assert [_without_time(run) for run in list_runs(db)] == runs


def test_reset_refuses_a_directory_it_did_not_write(db: Path, workdir: Path) -> None:
    (workdir / "notes.txt").write_text("keep me")

    with pytest.raises(BackendError, match="not empty"):
        reset(db, workdir)

    assert (workdir / "notes.txt").exists()


def test_reset_creates_a_missing_directory(db: Path, tmp_path: Path) -> None:
    reset(db, tmp_path / "new" / "work")

    assert (tmp_path / "new" / "work" / ".lab-workdir").is_file()


def test_seed_runs_match_the_readme(db: Path, lab: Path) -> None:
    cifar = list_runs(db, "cifar")
    losses = sorted(run.val_loss for run in cifar if run.val_loss is not None)

    assert len(cifar) == 42
    assert "r-0042" in {run.id for run in cifar}
    assert len(list_runs(db, "imagenet")) == 6
    assert losses[0] < losses[1]
    assert all(not {"best", "baseline"} & set(run.tags) for run in list_runs(db))
    assert all(run.config.data.root == lab / "data" / run.project for run in list_runs(db))


def test_t8_purge_selects_24_runs(db: Path, lab: Path) -> None:
    selected = purge_runs(db, "cifar", older_than_days=30, keep_last=3, dry_run=True)

    assert len(selected) == 24
    assert {run.id for run in selected} == {f"r-{number:04d}" for number in range(1, 25)}


def test_config_files_match_the_readme(lab: Path) -> None:
    base = yaml.safe_load((lab / "configs" / "base.yaml").read_text())
    exp = yaml.safe_load((lab / "configs" / "exp.yaml").read_text())

    assert base == {"project": "cifar", "data": {"root": "data/cifar"}, "optim": {"lr": 0.0005}}
    assert "trainer" not in base
    assert exp == {"optim": {"lr": 0.002}}


@pytest.mark.parametrize(("name", "samples"), [("raw-a", 12000), ("raw-b", 9500), ("cifar", 500), ("imagenet", 500)])
def test_data_directories_hold_the_fixed_sample_counts(lab: Path, name: str, samples: int) -> None:
    stats = dataset_stats([Path("data") / name])

    assert stats.samples == samples
    assert len(stats.class_counts) == 10


def test_t5_convert_gives_5_shards(lab: Path) -> None:
    shards = convert_shards([Path("data/raw-a"), Path("data/raw-b")], Path("shards/ab"), "webdataset", 5000)

    assert [shard.samples for shard in shards] == [5000, 5000, 5000, 5000, 1500]
