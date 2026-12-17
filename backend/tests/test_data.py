import tarfile
from collections.abc import Callable
from pathlib import Path

import pytest

from lab_backend import BackendError, ShardFormat, convert_shards, dataset_stats, read_shards
from lab_backend.data import write_samples


def _samples(count: int, label: str = "cat") -> list[dict[str, object]]:
    return [{"label": label, "channels": [float(index), 1.0, 2.0 * index]} for index in range(count)]


@pytest.fixture
def raw(workdir: Path) -> Path:
    """`raw/` with 2 files: 3 `cat` and 2 `dog` samples."""
    path = workdir / "raw"
    path.mkdir()
    write_samples(path / "part-000.jsonl", _samples(3))
    write_samples(path / "part-001.jsonl", _samples(2, label="dog"))
    return path


def test_stats_count_labels_and_compute_channels(raw: Path) -> None:
    stats = dataset_stats([raw])

    assert stats.samples == 5
    assert stats.class_counts == {"cat": 3, "dog": 2}
    # channel 0 holds 0, 1, 2, 0, 1: mean 0.8, variance 0.56
    assert stats.channel_mean == pytest.approx((0.8, 1.0, 1.6))
    assert stats.channel_std == pytest.approx((0.56**0.5, 0.0, 2 * 0.56**0.5))


def test_stats_accept_files_and_directories(raw: Path) -> None:
    stats = dataset_stats([raw / "part-001.jsonl", raw])

    assert stats.class_counts == {"cat": 3, "dog": 4}


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda workdir: workdir / "missing", "does not exist"),
        (lambda workdir: workdir, "no .jsonl files"),
    ],
)
def test_stats_reject_a_bad_source(workdir: Path, make: Callable[[Path], Path], message: str) -> None:
    with pytest.raises(BackendError, match=message):
        dataset_stats([make(workdir)])


@pytest.mark.parametrize("line", ["not json", '{"label": "cat"}', '{"label": 1, "channels": [1, 2, 3]}', "[1]"])
def test_stats_reject_a_line_that_is_not_a_sample(workdir: Path, line: str) -> None:
    (workdir / "bad.jsonl").write_text(line + "\n")

    with pytest.raises(BackendError, match=r"line 1 of .* is not a sample"):
        dataset_stats([workdir / "bad.jsonl"])


def test_stats_reject_empty_sources(workdir: Path) -> None:
    write_samples(workdir / "empty.jsonl", [])

    with pytest.raises(BackendError, match="no samples"):
        dataset_stats([workdir / "empty.jsonl"])


def test_webdataset_shards_hold_samples_with_global_names(raw: Path, workdir: Path) -> None:
    shards = convert_shards([raw], workdir / "shards", "webdataset", shard_size=2)

    assert [(shard.path.name, shard.samples) for shard in shards] == [
        ("shard-00000.tar", 2),
        ("shard-00001.tar", 2),
        ("shard-00002.tar", 1),
    ]
    with tarfile.open(shards[1].path) as tar:
        assert tar.getnames() == ["000000002.json", "000000003.json"]
    assert all(shard.size_bytes == shard.path.stat().st_size for shard in shards)


def test_parquet_shards_hold_json_lines(raw: Path, workdir: Path) -> None:
    shards = convert_shards([raw], workdir / "shards", "parquet", shard_size=4)

    assert [(shard.path.name, shard.samples) for shard in shards] == [
        ("shard-00000.parquet", 4),
        ("shard-00001.parquet", 1),
    ]
    assert dataset_stats([shards[1].path]).class_counts == {"dog": 1}


@pytest.mark.parametrize("format", ["parquet", "webdataset"])
def test_converting_twice_gives_the_same_bytes(raw: Path, workdir: Path, format: ShardFormat) -> None:
    first = convert_shards([raw], workdir / "one", format, shard_size=2)
    second = convert_shards([raw], workdir / "two", format, shard_size=2)

    assert [shard.path.read_bytes() for shard in first] == [shard.path.read_bytes() for shard in second]


@pytest.mark.parametrize("format", ["parquet", "webdataset"])
def test_read_shards_gives_what_convert_wrote(raw: Path, workdir: Path, format: ShardFormat) -> None:
    written = convert_shards([raw], workdir / "shards", format, shard_size=2)

    assert read_shards(Path("shards")) == written


def test_read_shards_of_a_missing_directory_is_empty(workdir: Path) -> None:
    assert read_shards(workdir / "missing") == []


def test_convert_rejects_a_directory_that_is_not_empty(raw: Path, workdir: Path) -> None:
    with pytest.raises(BackendError, match="not empty"):
        convert_shards([raw], raw, "parquet", shard_size=2)


def test_convert_rejects_a_shard_size_below_one(raw: Path, workdir: Path) -> None:
    with pytest.raises(BackendError, match="at least 1"):
        convert_shards([raw], workdir / "shards", "parquet", shard_size=0)

    assert not (workdir / "shards").exists()


def test_convert_writes_nothing_when_a_source_has_a_bad_line(raw: Path, workdir: Path) -> None:
    (raw / "part-002.jsonl").write_text("not json\n")

    with pytest.raises(BackendError, match="not a sample"):
        convert_shards([raw], workdir / "shards", "parquet", shard_size=2)

    assert not (workdir / "shards").exists()


def test_convert_rejects_a_file_as_output(raw: Path) -> None:
    with pytest.raises(BackendError, match="is a file"):
        convert_shards([raw], raw / "part-000.jsonl", "parquet", shard_size=2)


def test_convert_rejects_a_missing_source(workdir: Path) -> None:
    with pytest.raises(BackendError, match="does not exist"):
        convert_shards([workdir / "missing"], workdir / "shards", "parquet", shard_size=2)


def test_convert_rejects_sources_without_samples(workdir: Path) -> None:
    write_samples(workdir / "empty.jsonl", [])

    with pytest.raises(BackendError, match="no samples"):
        convert_shards([workdir / "empty.jsonl"], workdir / "shards", "parquet", shard_size=2)

    assert not (workdir / "shards").exists()
