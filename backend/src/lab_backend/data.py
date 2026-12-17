"""Dataset samples: statistics and conversion into shards."""

import io
import json
import math
import tarfile
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from lab_backend.errors import BackendError

ShardFormat = Literal["parquet", "webdataset"]
Sample = Mapping[str, object]

_SUFFIXES: dict[ShardFormat, str] = {"parquet": ".parquet", "webdataset": ".tar"}
_FORMATS: dict[str, ShardFormat] = {suffix: format for format, suffix in _SUFFIXES.items()}
_CHANNELS = 3


@dataclass(frozen=True)
class Shard:
    """
    One shard file.

    Attributes:
        path: The resolved path of the file.
        format: The shard format.
        samples: The number of samples in the file.
        size_bytes: The size of the file on disk.
    """

    path: Path
    format: ShardFormat
    samples: int
    size_bytes: int


@dataclass(frozen=True)
class DatasetStats:
    """
    The statistics of a set of samples.

    Attributes:
        samples: The number of samples.
        class_counts: The number of samples per label, sorted by label.
        channel_mean: The mean of each channel.
        channel_std: The population standard deviation of each channel.
    """

    samples: int
    class_counts: dict[str, int]
    channel_mean: tuple[float, float, float]
    channel_std: tuple[float, float, float]


def write_samples(path: Path, samples: Iterable[Sample]) -> None:
    """Write samples as JSON lines, one sample per line. Reset uses it for the raw files."""
    path.write_text("".join(json.dumps(sample) + "\n" for sample in samples))


def dataset_stats(sources: list[Path]) -> DatasetStats:
    """
    Count the samples per label and compute the mean and standard deviation of each channel.

    A source is a file of JSON lines, or a directory whose `*.jsonl` files are read in name order.

    Raises:
        BackendError: A source is missing, the sources have no samples, or a line is not a sample.
    """
    counts: Counter[str] = Counter()
    sums = [0.0] * _CHANNELS
    squares = [0.0] * _CHANNELS
    samples = _read_all(sources)
    for label, channels in samples:
        counts[label] += 1
        for index, value in enumerate(channels):
            sums[index] += value
            squares[index] += value * value
    total = len(samples)
    means = [value / total for value in sums]
    stds = [math.sqrt(max(square / total - mean * mean, 0.0)) for square, mean in zip(squares, means, strict=True)]
    return DatasetStats(
        samples=total,
        class_counts=dict(sorted(counts.items())),
        channel_mean=(means[0], means[1], means[2]),
        channel_std=(stds[0], stds[1], stds[2]),
    )


def convert_shards(sources: list[Path], out: Path, format: ShardFormat, shard_size: int) -> list[Shard]:
    """
    Convert samples into shards of `shard_size` samples, the last one smaller, and return the shards.

    The shards are `shard-00000.tar` (webdataset) or `shard-00000.parquet` in `out`. A webdataset shard is a tar
    with one member per sample, named by a global index. A parquet shard holds JSON lines. The same input gives
    the same bytes.

    It reads every sample before it writes, so a bad source leaves no shards.

    Raises:
        BackendError: `shard_size` is less than 1, `out` is a file or a directory that is not empty, a source is
            not valid, or the sources have no samples.
    """
    if shard_size < 1:
        raise BackendError("shard_size must be at least 1")
    if out.is_file():
        raise BackendError(f"output {str(out)!r} is a file")
    if out.is_dir() and any(out.iterdir()):
        raise BackendError(f"output {str(out)!r} exists and is not empty")
    samples = _read_all(sources)
    out.mkdir(parents=True, exist_ok=True)
    for number, start in enumerate(range(0, len(samples), shard_size)):
        path = out / f"shard-{number:05d}{_SUFFIXES[format]}"
        records = [{"label": label, "channels": channels} for label, channels in samples[start : start + shard_size]]
        if format == "webdataset":
            _write_tar(path, records, first_index=start)
        else:
            write_samples(path, records)
    return read_shards(out)


def read_shards(out: Path) -> list[Shard]:
    """Read back the shards in `out`, in name order. A missing `out` gives an empty list."""
    shards = []
    for path in sorted(out.resolve().glob("shard-*")):
        format = _FORMATS.get(path.suffix)
        if format == "webdataset":
            with tarfile.open(path) as tar:
                samples = len(tar.getmembers())
        elif format == "parquet":
            samples = len([line for line in path.read_text().splitlines() if line])
        else:
            continue
        shards.append(Shard(path, format, samples, path.stat().st_size))
    return shards


def _read_all(sources: list[Path]) -> list[tuple[str, list[float]]]:
    samples = list(_read_samples(_expand(sources)))
    if not samples:
        raise BackendError("the sources have no samples")
    return samples


def _expand(sources: list[Path]) -> list[Path]:
    """Turn the sources into a list of files: a directory gives its `*.jsonl` files in name order."""
    if not sources:
        raise BackendError("no sources given")
    files = []
    for source in sources:
        if source.is_dir():
            found = sorted(source.glob("*.jsonl"))
            if not found:
                raise BackendError(f"no .jsonl files in {str(source)!r}")
            files.extend(found)
        elif source.is_file():
            files.append(source)
        else:
            raise BackendError(f"source {str(source)!r} does not exist")
    return files


def _read_samples(files: list[Path]) -> Iterator[tuple[str, list[float]]]:
    """Yield the label and the channels of each sample, and raise `BackendError` for a line that is not a sample."""
    for path in files:
        with path.open() as lines:
            for number, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                try:
                    sample = json.loads(line)
                    label, values = sample["label"], [float(value) for value in sample["channels"]]
                    if not isinstance(label, str) or len(values) != _CHANNELS:
                        raise ValueError("a sample needs a string label and 3 channels")
                except (ValueError, TypeError, KeyError) as error:
                    raise BackendError(f"line {number} of {str(path)!r} is not a sample") from error
                yield label, values


def _write_tar(path: Path, records: Sequence[Sample], first_index: int) -> None:
    """Write a tar with fixed member metadata, so the same records give the same bytes."""
    with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as tar:
        for offset, record in enumerate(records):
            data = json.dumps(record).encode()
            info = tarfile.TarInfo(f"{first_index + offset:09d}.json")
            info.size = len(data)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
