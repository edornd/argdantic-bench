import multiprocessing
from dataclasses import replace
from pathlib import Path

from lab_calls import CallRecord, append_record, read_records

_RECORD = CallRecord(
    run_id="t-1",
    variant="argdantic",
    argv=("train", "launch", "--data.root", "data/cifar"),
    cwd="/work",
    started_at="2026-12-17T10:00:00+00:00",
    duration_s=0.25,
    exit_code=0,
    stdout="ok\n",
    stderr="",
    signal=None,
)


def test_json_round_trip() -> None:
    assert CallRecord.from_json(_RECORD.to_json()) == _RECORD


def test_to_json_is_one_line() -> None:
    record = replace(_RECORD, stdout="a\nb\n", stderr="c\n")

    assert "\n" not in record.to_json()


def test_append_creates_the_log(tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"

    append_record(log, _RECORD)

    assert read_records(log) == [_RECORD]


def test_records_keep_their_order(tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"
    records = [replace(_RECORD, exit_code=code) for code in (0, 2, 1)]

    for record in records:
        append_record(log, record)

    assert read_records(log) == records


def test_non_ascii_output_survives(tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"
    record = replace(_RECORD, stdout="loss → 0.5 ✓\n", signal=15)

    append_record(log, record)

    assert read_records(log) == [record]


def test_concurrent_appends_write_whole_lines(tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"
    sizes = [100_000, 200_000, 300_000] * 4
    context = multiprocessing.get_context("spawn")
    workers = [context.Process(target=append_record, args=(log, replace(_RECORD, stdout="x" * size))) for size in sizes]

    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=60)

    assert sorted(len(record.stdout) for record in read_records(log)) == sorted(sizes)
