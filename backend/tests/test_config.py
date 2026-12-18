from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from lab_backend import TrainConfig

_REQUIRED = {"data": {"root": "data/cifar"}, "tracker": {"token": "s3cret"}}


def test_defaults_match_the_readme_table() -> None:
    config = TrainConfig.model_validate(_REQUIRED)

    dumped = config.model_dump(exclude={"tracker"})

    assert dumped == {
        "project": "default",
        "data": {"root": Path("data/cifar"), "batch_size": 64, "num_workers": 4, "augment": True},
        "model": {"arch": "vit-s", "pretrained": True, "dropout": 0.0, "drop_path": 0.1},
        "optim": {"name": "adamw", "lr": 0.0003, "weight_decay": 0.01, "momentum": 0.9},
        "schedule": {"epochs": 100, "warmup_epochs": 5, "scheduler": "cosine"},
        "trainer": {"gpus": 1, "seed": 0, "precision": "32-true", "grad_clip": 1.0},
    }


@pytest.mark.parametrize("missing", ["data", "tracker"])
def test_root_and_token_are_required(missing: str) -> None:
    values = {key: value for key, value in _REQUIRED.items() if key != missing}

    with pytest.raises(ValidationError):
        TrainConfig.model_validate(values)


def test_a_value_outside_the_choices_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TrainConfig.model_validate({**_REQUIRED, "trainer": {"precision": "bf16"}})


def test_an_unknown_key_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TrainConfig.model_validate({**_REQUIRED, "lr": 0.1})


def test_printing_a_config_does_not_show_the_token() -> None:
    config = TrainConfig.model_validate(_REQUIRED)

    assert "s3cret" not in str(config)
    assert "s3cret" not in repr(config)


def test_a_validation_error_does_not_show_the_token() -> None:
    with pytest.raises(ValidationError) as error:
        TrainConfig.model_validate({"tracker": {"token": "s3cret"}})

    assert "s3cret" not in str(error.value)


def test_every_setting_has_a_description() -> None:
    def leaves(model: type[BaseModel]) -> list[str]:
        names = []
        for name, field in model.model_fields.items():
            if isinstance(field.annotation, type) and issubclass(field.annotation, BaseModel):
                names += leaves(field.annotation)
            elif not field.description:
                names.append(f"{model.__name__}.{name}")
        return names

    assert leaves(TrainConfig) == []
