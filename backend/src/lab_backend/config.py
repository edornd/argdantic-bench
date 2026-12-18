"""The settings of a training run."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class Section(BaseModel):
    """
    The base of the config models: frozen, and unknown keys are an error.

    Errors do not repeat the input, because the input holds the tracker token.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class DataConfig(Section):
    """Where the data is and how to load it."""

    root: Path = Field(description="directory of the training data")
    batch_size: int = Field(64, description="samples per batch")
    num_workers: int = Field(4, description="data loader worker processes")
    augment: bool = Field(True, description="apply data augmentation")


class ModelConfig(Section):
    """The network to train."""

    arch: Literal["vit-s", "vit-b", "resnet50"] = Field("vit-s", description="network architecture")
    pretrained: bool = Field(True, description="start from pretrained weights")
    dropout: float = Field(0.0, description="dropout rate")
    drop_path: float = Field(0.1, description="stochastic depth (drop path) rate")


class OptimConfig(Section):
    """The optimizer."""

    name: Literal["adamw", "sgd"] = Field("adamw", description="optimizer")
    lr: float = Field(0.0003, description="learning rate")
    weight_decay: float = Field(0.01, description="weight decay")
    momentum: float = Field(0.9, description="SGD momentum")


class ScheduleConfig(Section):
    """The length of the run and the learning-rate schedule."""

    epochs: int = Field(100, description="training epochs")
    warmup_epochs: int = Field(5, description="learning-rate warmup epochs")
    scheduler: Literal["cosine", "step", "constant"] = Field("cosine", description="learning-rate schedule")


class TrainerConfig(Section):
    """The hardware and the numeric settings."""

    gpus: int = Field(1, description="number of GPUs")
    seed: int = Field(0, description="random seed")
    precision: Literal["bf16-mixed", "16-mixed", "32-true"] = Field("32-true", description="numeric precision")
    grad_clip: float = Field(1.0, description="gradient clipping norm")


class TrackerConfig(Section):
    """The experiment tracker. Each variant reads the token from `LAB_TRACKER_TOKEN`."""

    token: SecretStr = Field(description="experiment tracker token")


class TrainConfig(Section):
    """The 21 settings of `lab train launch`."""

    project: str = Field("default", description="project of the run")
    data: DataConfig
    model: ModelConfig = ModelConfig()
    optim: OptimConfig = OptimConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    trainer: TrainerConfig = TrainerConfig()
    tracker: TrackerConfig
