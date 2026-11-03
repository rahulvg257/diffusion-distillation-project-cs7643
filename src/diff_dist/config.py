"""Typed experiment configuration: nested dataclasses loaded from one YAML file.

Unknown keys are rejected so that a typo in a YAML file cannot silently fall back to
a default. ``to_dict`` produces a plain, JSON/YAML-serializable mapping that is dumped
verbatim into every checkpoint and ``eval.json`` (spec Sec. 9). Defaults follow the
hyperparameter table of ``docs/pseudocode/baseline_pusht_edm_teacher.tex``.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, get_type_hints

import yaml

logger = logging.getLogger(__name__)

PUBLISHED_UNET_WIDTHS = (512, 1024, 2048)
# Song & Dhariwal (2023), Eq. 8: pseudo-Huber constant c = 0.00054 * sqrt(D).
PSEUDO_HUBER_C_FACTOR = 0.00054
DP_TEST_SEED_START = 100000
VALIDATION_SEED_START = 200000


@dataclass
class DataConfig:
    """Replay buffer location, split and horizons (Alg. 1)."""

    zarr_path: str = "data/pusht/pusht_cchi_v7_replay.zarr"
    val_fraction: float = 0.10
    split_seed: int = 42
    max_train_episodes: int | None = None
    obs_horizon: int = 2
    pred_horizon: int = 16
    action_horizon: int = 8
    image_size: int = 96
    crop_size: int = 84
    # Loader settings of the released DP Push-T image run.
    num_workers: int = 8
    persistent_workers: bool = False
    pin_memory: bool = True


@dataclass
class EncoderConfig:
    """ResNet-18 + spatial softmax + linear projection (Alg. 2)."""

    num_keypoints: int = 32
    feature_dim: int = 64
    group_norm_channels_per_group: int = 16
    softmax_temperature: float = 1.0


@dataclass
class UNetConfig:
    """FiLM-conditioned 1-D U-Net widths and layer shapes (Alg. 3)."""

    down_dims: tuple[int, ...] = PUBLISHED_UNET_WIDTHS
    kernel_size: int = 5
    n_groups: int = 8
    noise_embed_dim: int = 128


@dataclass
class EDMConfig:
    """EDM preconditioning and noise-level constants (Karras et al., 2022)."""

    sigma_data: float = 0.5
    p_mean: float = -1.2
    p_std: float = 1.2
    sigma_min: float = 0.002
    sigma_max: float = 80.0
    rho: float = 7.0


@dataclass
class SamplerConfig:
    """Heun probability-flow ODE sampler (Alg. 5)."""

    num_steps: int = 18
    clip_denoised: bool = True


@dataclass
class LossConfig:
    """Distance used inside the weighted EDM objective (Alg. 4)."""

    distance: Literal["pseudo_huber", "l2"] = "pseudo_huber"
    pseudo_huber_c_factor: float = PSEUDO_HUBER_C_FACTOR


@dataclass
class EMAConfig:
    """Diffusion Policy ``EMAModel.get_decay`` constants."""

    inv_gamma: float = 1.0
    power: float = 0.75
    min_value: float = 0.0
    max_value: float = 0.9999
    update_after_step: int = 0


@dataclass
class OptimConfig:
    """AdamW and cosine schedule with linear warm-up (DP)."""

    lr: float = 1.0e-4
    weight_decay: float = 1.0e-6
    betas: tuple[float, float] = (0.95, 0.999)
    eps: float = 1.0e-8
    warmup_steps: int = 500


@dataclass
class TrainConfig:
    """Training loop budget, seeding, device and output location."""

    seed: int = 42
    epochs: int = 300
    batch_size: int = 64
    checkpoint_every_epochs: int = 50
    validate_every_epochs: int = 50
    device: str = "auto"
    output_dir: str = "outputs/teacher_pusht"
    max_steps_per_epoch: int | None = None
    log_every_steps: int = 50


@dataclass
class EvalConfig:
    """Fixed seed sets, episode budget and bootstrap settings (Alg. 7)."""

    test_seed_start: int = DP_TEST_SEED_START
    n_test: int = 50
    val_seed_start: int = VALIDATION_SEED_START
    n_val: int = 20
    max_steps: int = 300
    success_threshold: float = 0.95
    bootstrap_samples: int = 1000
    bootstrap_seed: int = 0


@dataclass
class Config:
    """Top-level configuration for the EDM teacher baseline."""

    data: DataConfig = field(default_factory=DataConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    unet: UNetConfig = field(default_factory=UNetConfig)
    edm: EDMConfig = field(default_factory=EDMConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    ema: EMAConfig = field(default_factory=EMAConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self) -> None:
        """Reject budgets that would leave the final epoch unvalidated (Sec. 7.2)."""
        every = self.train.validate_every_epochs
        if every <= 0 or self.train.epochs % every != 0:
            raise ValueError(
                f"train.epochs={self.train.epochs} must be a positive multiple of "
                f"train.validate_every_epochs={every}"
            )
        if self.data.crop_size >= self.data.image_size:
            raise ValueError(
                f"data.crop_size={self.data.crop_size} must be smaller than "
                f"data.image_size={self.data.image_size}"
            )


def flatten_config(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten a nested config mapping to ``section.key`` -> value."""
    flat: dict[str, Any] = {}
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(flatten_config(value, path))
        else:
            flat[path] = value
    return flat


def _coerce(value: Any, type_hint: Any) -> Any:
    """Coerce YAML scalars/lists to the dataclass field type where unambiguous."""
    origin = getattr(type_hint, "__origin__", None)
    if origin is tuple and isinstance(value, list):
        return tuple(value)
    return value


def from_dict(cls: type, data: dict[str, Any], path: str = "") -> Any:
    """Recursively build dataclass ``cls`` from ``data``, rejecting unknown keys."""
    if not isinstance(data, dict):
        raise TypeError(f"Expected a mapping at '{path or '<root>'}', got {type(data)}")
    known = {f.name: f for f in fields(cls)}
    # Field annotations are strings under ``from __future__ import annotations``.
    hints = get_type_hints(cls)
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(
            f"Unknown config keys at '{path or '<root>'}': {sorted(unknown)}; "
            f"allowed: {sorted(known)}"
        )
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        field_type = hints[name]
        child_path = f"{path}.{name}" if path else name
        if is_dataclass(field_type) and isinstance(field_type, type):
            kwargs[name] = from_dict(field_type, value, child_path)
        else:
            kwargs[name] = _coerce(value, field_type)
    return cls(**kwargs)


def to_dict(cfg: Any) -> dict[str, Any]:
    """Serialize a config dataclass to plain Python containers (tuples -> lists)."""
    return _plain(dataclasses.asdict(cfg))


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def load_config(path: str | Path) -> Config:
    """Load a YAML file into a :class:`Config`; an empty file yields all defaults."""
    with Path(path).open("r") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        data = {}
    return from_dict(Config, data)


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    """Apply ``section.key=value`` overrides (values parsed as YAML scalars)."""
    data = to_dict(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must have the form section.key=value")
        dotted, raw = item.split("=", 1)
        keys = dotted.split(".")
        node = data
        for key in keys[:-1]:
            if key not in node:
                raise ValueError(f"Unknown override path '{dotted}'")
            node = node[key]
        if keys[-1] not in node:
            raise ValueError(f"Unknown override path '{dotted}'")
        node[keys[-1]] = yaml.safe_load(raw)
        logger.info("Config override: %s = %r", dotted, node[keys[-1]])
    return from_dict(Config, data)


def resolve_device(requested: str) -> str:
    """Map ``auto`` to the best available backend (cuda > mps > cpu)."""
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
