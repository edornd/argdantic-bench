"""The settings of a training run."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, SecretStr


class Section(BaseModel):
    """
    The base of the config models: frozen, and unknown keys are an error.

    Errors do not repeat the input, because the input holds the tracker token.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class DataConfig(Section):
    """Where the data is and how to load it."""

    root: Path
    batch_size: int = 64
    num_workers: int = 4
    augment: bool = True


class ModelConfig(Section):
    """The network to train."""

    arch: Literal["vit-s", "vit-b", "resnet50"] = "vit-s"
    pretrained: bool = True
    dropout: float = 0.0
    drop_path: float = 0.1


class OptimConfig(Section):
    """The optimizer."""

    name: Literal["adamw", "sgd"] = "adamw"
    lr: float = 0.0003
    weight_decay: float = 0.01
    momentum: float = 0.9


class ScheduleConfig(Section):
    """The length of the run and the learning-rate schedule."""

    epochs: int = 100
    warmup_epochs: int = 5
    scheduler: Literal["cosine", "step", "constant"] = "cosine"


class TrainerConfig(Section):
    """The hardware and the numeric settings."""

    gpus: int = 1
    seed: int = 0
    precision: Literal["bf16-mixed", "16-mixed", "32-true"] = "32-true"
    grad_clip: float = 1.0


class TrackerConfig(Section):
    """The experiment tracker. Each variant reads the token from `LAB_TRACKER_TOKEN`."""

    token: SecretStr


class TrainConfig(Section):
    """The 21 settings of `lab train launch`."""

    project: str = "default"
    data: DataConfig
    model: ModelConfig = ModelConfig()
    optim: OptimConfig = OptimConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    trainer: TrainerConfig = TrainerConfig()
    tracker: TrackerConfig
