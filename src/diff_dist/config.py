"""Typed experiment configuration: nested dataclasses loaded from one YAML file.

Unknown keys are rejected so that a typo in a YAML file cannot silently fall back to
a default. ``to_dict`` produces a plain, JSON/YAML-serializable mapping that is dumped
verbatim into every checkpoint and ``eval.json`` (spec Sec. 9). Defaults follow the
hyperparameter table of
``docs/pseudocode/milestone/baseline_pusht_edm_teacher.tex``.

The sections ``student``, ``latency`` and ``recovery`` and the field
``sampler.kind`` belong to the final stage; their defaults follow the
hyperparameter table (final Sec. 8) of
``docs/pseudocode/final/final_pusht_ctm_student_recovery.tex``.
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

# Final-stage choices (final Secs. 3-6). Samplers a planning call can use.
SAMPLER_HEUN = "heun"
SAMPLER_EULER = "euler"
SAMPLER_STUDENT = "student"
SAMPLER_KINDS = (SAMPLER_HEUN, SAMPLER_EULER, SAMPLER_STUDENT)
# Final Alg. 7: what to do with plan entries whose control step has passed.
STALE_SKIP = "skip"
STALE_REPLAY = "replay"
STALE_RULES = (STALE_SKIP, STALE_REPLAY)
# Final Sec. 3.3: regression target of the denoising (DSM) term.
DSM_TARGET_DIAGONAL = "diagonal"
DSM_TARGET_JUMP_TO_MIN = "jump_to_min"
DSM_TARGETS = (DSM_TARGET_DIAGONAL, DSM_TARGET_JUMP_TO_MIN)
# Final Eq. 3: ``student.dsm_weight`` is this keyword or a fixed non-negative float.
DSM_WEIGHT_ADAPTIVE = "adaptive"
# Final Table 1: arm name -> (sampler kind, step count N). ``T-1`` is the
# one-evaluation denoiser policy (Heun and Euler coincide at N = 1).
ARM_TEACHER_REFERENCE = "T-H18"
ARM_STUDENT = "S-1"
ARM_SAMPLERS: dict[str, tuple[str, int]] = {
    ARM_TEACHER_REFERENCE: (SAMPLER_HEUN, 18),
    ARM_STUDENT: (SAMPLER_STUDENT, 1),
    "T-H8": (SAMPLER_HEUN, 8),
    "T-H4": (SAMPLER_HEUN, 4),
    "T-H2": (SAMPLER_HEUN, 2),
    "T-1": (SAMPLER_HEUN, 1),
    "T-E8": (SAMPLER_EULER, 8),
    "T-E4": (SAMPLER_EULER, 4),
    "T-E2": (SAMPLER_EULER, 2),
    "T-E18": (SAMPLER_EULER, 18),
}
# Final Table 1, caption: recovery arms in priority order (T-E18 has no recovery
# cell); the two arms that also run with physics live during inference.
RECOVERY_ARM_PRIORITY = (
    ARM_TEACHER_REFERENCE,
    ARM_STUDENT,
    "T-H8",
    "T-H4",
    "T-H2",
    "T-1",
    "T-E4",
    "T-E8",
    "T-E2",
)
LIVE_ARMS = (ARM_TEACHER_REFERENCE, ARM_STUDENT)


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
    # Final Sec. 4: sampler behind a planning call (Heun-N, Euler-N or the student).
    kind: Literal["heun", "euler", "student"] = SAMPLER_HEUN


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
class StudentConfig:
    """CTM student and its distillation (final Secs. 2-3, hyperparameters Sec. 8)."""

    # Teacher checkpoint the student is distilled from (final Sec. 1, fixed inputs).
    teacher_checkpoint: str = "outputs/teacher_pusht_seed42/checkpoints/best.pt"
    # M: Karras levels of the distillation grid = the teacher's sampling grid.
    n_levels: int = 18
    # Dropout rate p of every student and target pass during training (CP).
    dropout: float = 0.2
    # mu of the target network; 0 = current student under stop-gradient (CP code).
    target_decay: float = 0.0
    dsm_target: Literal["diagonal", "jump_to_min"] = DSM_TARGET_DIAGONAL
    # "adaptive" (final Eq. 3, CTM Sec. 3.3) or a fixed non-negative weight w.
    dsm_weight: str | float = DSM_WEIGHT_ADAPTIVE
    # alpha and beta of final Eq. 3.
    ctm_scale: float = 1.0
    dsm_scale: float = 1.0
    # epsilon_w of final Eq. 3.
    adaptive_weight_eps: float = 1.0e-8
    # DSM times, Karras-ramp half: xi ~ U[0, dsm_ramp_max] (CTM App. D / CP code).
    dsm_ramp_max: float = 0.7
    # Standard deviation of the student's prior draw x_T (normalized action
    # units); None means sigma_max, the teacher's own draw (final Alg. 5).
    prior_scale: float | None = None


@dataclass
class LatencyConfig:
    """Wall-clock latency measurement and the latency model (final Algs. 7-8)."""

    n_warmup: int = 20
    n_measure: int = 200
    # Control period Delta t in seconds (Push-T runs at 10 Hz).
    control_period_s: float = 0.1
    stale_rule: Literal["skip", "replay"] = STALE_SKIP
    # Seed of the noise generator used by the timed planning calls.
    noise_seed: int = 0


@dataclass
class RecoveryConfig:
    """Perturbation-recovery study and its analysis (final Secs. 6-7)."""

    # Snapshot seeds are the DP test seeds (milestone report Sec. 3.3).
    snapshot_seed_start: int = DP_TEST_SEED_START
    n_snapshot_seeds: int = 50
    # t_snap: control step of the reference rollout at which the state is stored.
    snapshot_step: int = 50
    # Block displacement levels delta in simulator units (pixels of the 512 window).
    levels: tuple[float, ...] = (0.0, 10.0, 20.0, 40.0)
    # Block rotation Delta theta in radians applied with every displacement.
    rotation: float = 0.0
    # S_max: control steps of every recovery trial.
    max_steps: int = 250
    # Study seed (varsigma) of the per-trial noise generators.
    study_seed: int = 0
    arms: tuple[str, ...] = RECOVERY_ARM_PRIORITY
    live_arms: tuple[str, ...] = LIVE_ARMS
    # K: noise draws per start history in the action-gap diagnostic (final Alg. 12).
    action_gap_draws: int = 4
    # Start histories per batched network call of the action-gap diagnostic.
    action_gap_batch_histories: int = 16
    # B and seed of the snapshot-cluster bootstrap (final Alg. 13).
    bootstrap_samples: int = 10000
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
    student: StudentConfig = field(default_factory=StudentConfig)
    latency: LatencyConfig = field(default_factory=LatencyConfig)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)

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
        if self.sampler.kind not in SAMPLER_KINDS:
            raise ValueError(
                f"sampler.kind='{self.sampler.kind}' must be one of {SAMPLER_KINDS}"
            )
        _validate_student(self.student)
        _validate_latency(self.latency)
        _validate_recovery(self.recovery)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_student(student: StudentConfig) -> None:
    """Range checks of the ``student`` section (final Sec. 8)."""
    if student.n_levels < 2:
        raise ValueError(
            f"student.n_levels={student.n_levels} must be >= 2 (adjacent t > u)"
        )
    if not 0.0 <= student.dropout < 1.0:
        raise ValueError(f"student.dropout={student.dropout} must lie in [0, 1)")
    if not 0.0 <= student.target_decay < 1.0:
        raise ValueError(
            f"student.target_decay={student.target_decay} must lie in [0, 1)"
        )
    if student.dsm_target not in DSM_TARGETS:
        raise ValueError(
            f"student.dsm_target='{student.dsm_target}' must be one of {DSM_TARGETS}"
        )
    weight = student.dsm_weight
    if weight != DSM_WEIGHT_ADAPTIVE and not (_is_number(weight) and weight >= 0):
        raise ValueError(
            f"student.dsm_weight={weight!r} must be '{DSM_WEIGHT_ADAPTIVE}' or a "
            "non-negative number"
        )
    if student.ctm_scale <= 0 or student.dsm_scale < 0:
        raise ValueError(
            f"student.ctm_scale={student.ctm_scale} must be > 0 and "
            f"student.dsm_scale={student.dsm_scale} must be >= 0"
        )
    if student.adaptive_weight_eps <= 0:
        raise ValueError(
            f"student.adaptive_weight_eps={student.adaptive_weight_eps} must be > 0"
        )
    if not 0.0 < student.dsm_ramp_max <= 1.0:
        raise ValueError(
            f"student.dsm_ramp_max={student.dsm_ramp_max} must lie in (0, 1]"
        )
    if student.prior_scale is not None and student.prior_scale <= 0:
        raise ValueError(
            f"student.prior_scale={student.prior_scale} must be positive or null"
        )


def _validate_latency(latency: LatencyConfig) -> None:
    """Range checks of the ``latency`` section (final Algs. 7-8)."""
    if latency.n_warmup < 0 or latency.n_measure < 1:
        raise ValueError(
            f"latency.n_warmup={latency.n_warmup} must be >= 0 and "
            f"latency.n_measure={latency.n_measure} must be >= 1"
        )
    if latency.control_period_s <= 0:
        raise ValueError(
            f"latency.control_period_s={latency.control_period_s} must be positive"
        )
    if latency.stale_rule not in STALE_RULES:
        raise ValueError(
            f"latency.stale_rule='{latency.stale_rule}' must be one of {STALE_RULES}"
        )


def _validate_recovery(recovery: RecoveryConfig) -> None:
    """Range checks of the ``recovery`` section (final Secs. 6-7)."""
    levels = recovery.levels
    if len(levels) == 0 or any(level < 0 for level in levels):
        raise ValueError(f"recovery.levels={levels} must be non-empty and >= 0")
    if len(set(levels)) != len(levels):
        raise ValueError(f"recovery.levels={levels} must not repeat a level")
    positive = {
        "n_snapshot_seeds": recovery.n_snapshot_seeds,
        "snapshot_step": recovery.snapshot_step,
        "max_steps": recovery.max_steps,
        "action_gap_draws": recovery.action_gap_draws,
        "action_gap_batch_histories": recovery.action_gap_batch_histories,
        "bootstrap_samples": recovery.bootstrap_samples,
    }
    for name, value in positive.items():
        if value < 1:
            raise ValueError(f"recovery.{name}={value} must be >= 1")
    unknown = [arm for arm in recovery.arms if arm not in ARM_SAMPLERS]
    if unknown:
        raise ValueError(
            f"recovery.arms contains unknown arms {unknown}; "
            f"known: {sorted(ARM_SAMPLERS)}"
        )
    missing = [arm for arm in recovery.live_arms if arm not in recovery.arms]
    if missing:
        raise ValueError(
            f"recovery.live_arms {missing} are not listed in recovery.arms"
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
