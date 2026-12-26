"""All settings live here, so every run can be recorded and repeated."""
from dataclasses import asdict, dataclass, fields

import yaml


@dataclass
class Config:
    name: str = "baseline"
    model: str = "mobilenetv3_large_100"
    pretrained: bool = True
    image_size: int = 384
    batch_size: int = 32  # per GPU
    epochs: int = 15
    lr: float = 5e-4
    weight_decay: float = 1e-2
    warmup_frac: float = 0.1
    patience: int = 5  # stop after this many epochs without a better validation kappa
    seed: int = 42
    workers: int = 4
    max_hours: float = 8.0  # stop cleanly before the cloud session is killed
    target_sensitivity: float = 0.90  # for "refer to a doctor", chosen on validation data

    @classmethod
    def load(cls, path, **overrides):
        with open(path, encoding="utf-8") as f:
            values = yaml.safe_load(f)
        values.update(overrides)
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown settings in {path}: {sorted(unknown)}")
        return cls(**values)

    def to_dict(self):
        return asdict(self)

    def training_identity(self):
        """Settings that must not change when a run is resumed."""
        skip = {"workers", "max_hours", "pretrained", "target_sensitivity", "patience"}
        return {k: v for k, v in asdict(self).items() if k not in skip}
