import json
from dataclasses import replace
from pathlib import Path

import pytest

from lab_calls import CallRecord, Category, Outcome, classify

_RECORDS = sorted((Path(__file__).parent / "records").glob("*/*.json"))


def _load(path: Path) -> tuple[CallRecord, Outcome]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    record = CallRecord.from_json(json.dumps(payload["record"]))
    expected = payload["expected"]
    return record, Outcome(expected["kind"], tuple(Category(name) for name in expected["categories"]))


@pytest.mark.parametrize("path", _RECORDS, ids=lambda path: f"{path.parent.name}/{path.stem}")
def test_recorded_call_gives_its_expected_outcome(path: Path) -> None:
    record, expected = _load(path)

    assert classify(record) == expected


@pytest.mark.parametrize("library", ["argdantic", "typer", "cliapp"])
def test_every_library_has_records_for_each_outcome(library: str) -> None:
    outcomes = [_load(path)[1] for path in _RECORDS if path.parent.name == library]

    kinds = {outcome.kind for outcome in outcomes}
    categories = {category for outcome in outcomes for category in outcome.categories}

    assert kinds == {"valid", "help", "failed", "invalid"}
    assert categories == set(Category)


def test_several_problems_keep_parse_order_and_count_the_first() -> None:
    record, _ = _load(Path(__file__).parent / "records" / "argdantic" / "three-problems.json")

    outcome = classify(record)

    assert outcome.categories == (Category.HALLUCINATED_FLAG, Category.MISSING_VALUE, Category.WRONG_TYPE)
    assert outcome.category is Category.HALLUCINATED_FLAG


def test_ablation_variant_uses_its_library_rules() -> None:
    record, expected = _load(Path(__file__).parent / "records" / "argdantic" / "wrong-type.json")

    assert classify(replace(record, variant="argdantic-no-schema")) == expected


def test_unknown_library_is_an_error() -> None:
    record, _ = _load(Path(__file__).parent / "records" / "typer" / "valid.json")

    with pytest.raises(ValueError, match="'click'"):
        classify(replace(record, variant="click-plain"))


def test_signal_is_a_failure_not_an_invalid_call() -> None:
    record, _ = _load(Path(__file__).parent / "records" / "typer" / "hallucinated-flag.json")

    assert classify(replace(record, signal=15, exit_code=143)) == Outcome("failed")


def test_exit_2_with_unknown_text_is_other() -> None:
    record, _ = _load(Path(__file__).parent / "records" / "typer" / "hallucinated-flag.json")

    assert classify(replace(record, stderr="something new\n")) == Outcome("invalid", (Category.OTHER,))


def test_cliapp_traceback_without_validation_error_is_failed() -> None:
    record, _ = _load(Path(__file__).parent / "records" / "cliapp" / "failed.json")

    assert "ValidationError" not in record.stderr
    assert classify(replace(record, stderr=record.stderr + "\nraise ValidationError\n")) == Outcome("failed")


def test_typer_message_that_wraps_in_the_box_still_matches() -> None:
    record, expected = _load(Path(__file__).parent / "records" / "typer" / "missing-value.json")
    wrapped = record.stderr.replace(
        "│ Option '--name' requires an argument.",
        "│ Option '--name' requires an                                                 │\n│ argument.",
    )

    assert wrapped != record.stderr
    assert classify(replace(record, stderr=wrapped)) == expected
