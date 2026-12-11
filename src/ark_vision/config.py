from dataclasses import asdict, dataclass, field
from pathlib import Path
import os
import tomllib


@dataclass
class DataConfig:
    root: str = ""
    image_size: int = 224
    workers: int = 8
    num_classes: int = 1000


@dataclass
class ModelConfig:
    family: str = "ark"
    size: str = "tiny"
    router: str = "learned"
    exact_ratio: float = 0.10
    threshold: float = 0.5
    sampled_queries: int = 10
    adapter_rank: int = 16
    query_chunk: int = 256
    approximation_weight: float = 1.0
    budget_rate: float = 0.1
    budget_max: float = 10.0


@dataclass
class TrainingConfig:
    epochs: int = 30
    schedule_epochs: int | None = None
    batch_size: int = 32
    accumulation: int = 1
    seed: int = 42
    precision: str = "bf16"
    lr: float = 0.0005
    min_lr: float = 0.000001
    warmup_epochs: int = 5
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    label_smoothing: float = 0.1
    log_every: int = 50


@dataclass
class Experiment:
    task: str = "classification"
    output_dir: str = "runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def as_dict(self):
        return asdict(self)

    def data_root(self):
        path = Path(os.path.expandvars(self.data.root)).expanduser()
        if not self.data.root or not path.is_dir():
            raise ValueError(f"Set data.root to the shared dataset directory; got {path!s}")
        return path

    def validate(self):
        if self.task not in {"classification", "detection", "segmentation"}:
            raise ValueError(f"Unknown task {self.task!r}")
        if self.model.family not in {"ark", "convnext", "vit", "swin", "vmamba", "vim"}:
            raise ValueError(f"Unknown backbone {self.model.family!r}")
        if self.model.size not in {"tiny", "small", "base"}:
            raise ValueError(f"Unknown size {self.model.size!r}")
        if self.model.router not in {"learned", "learned_topk", "random", "linear", "softmax"}:
            raise ValueError(f"Unknown routing mode {self.model.router!r}")
        if not 0 < self.model.exact_ratio < 1 or not 0 < self.model.threshold < 1:
            raise ValueError("model.exact_ratio and model.threshold must be between 0 and 1")
        if self.model.sampled_queries < 1 or self.model.adapter_rank < 0 or self.model.query_chunk < 1:
            raise ValueError("Invalid Ark query count, adapter rank, or query chunk size")
        if min(self.model.approximation_weight, self.model.budget_rate, self.model.budget_max) < 0:
            raise ValueError("Router loss weights and update rate must be nonnegative")
        if self.training.precision not in {"fp32", "bf16", "fp16"}:
            raise ValueError(f"Unknown precision {self.training.precision!r}")
        if min(self.training.epochs, self.training.batch_size, self.training.accumulation,
               self.training.log_every) < 1:
            raise ValueError("Epochs, batch size, accumulation, and log interval must be positive")
        if self.training.warmup_epochs < 0 or self.data.workers < 0:
            raise ValueError("Warmup epochs and workers must be nonnegative")
        schedule = self.training.schedule_epochs
        if schedule is not None and not 1 <= schedule <= self.training.epochs:
            raise ValueError("schedule_epochs must be between 1 and the total number of epochs")
        if self.data.image_size < 32 or self.data.image_size % 32:
            raise ValueError("data.image_size must be a positive multiple of 32")
        if self.data.num_classes < 2:
            raise ValueError("data.num_classes must be at least 2")


def experiment_from_dict(raw):
    raw = dict(raw)
    return Experiment(
        data=DataConfig(**raw.pop("data", {})),
        model=ModelConfig(**raw.pop("model", {})),
        training=TrainingConfig(**raw.pop("training", {})),
        **raw,
    )


def read_config(path):
    with Path(path).open("rb") as stream:
        return experiment_from_dict(tomllib.load(stream))
