"""Warm-start gate (final Sec. 10, step 2): a direct comparison of plans, no rollouts.

The warm-started student and arm ``T-1`` (the one-evaluation denoiser policy)
receive the same observation windows, taken from the validation episodes, and
the same noise. Final Sec. 2.2 bounds the difference of their clipped plans per
coordinate, in normalized units, by ``(sigma_min / sigma_max) |x_T - D(x_T, sigma_max)|``
with ``D`` the unclipped teacher denoiser. The gate checks that bound plus a
floating-point tolerance on the student's real sampling path
(:meth:`diff_dist.policy.Policy.sample`). No rollout score is inferred from it.

CLI: ``python -m diff_dist.warm_start_gate --config configs/student_pusht.yaml
--output-dir DIR [--n-windows 256] [--batch-size 32] [--override ...]``.
Exits with status 1 if the bound is violated.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from diff_dist.checkpoint import git_hash, load_checkpoint, teacher_net_from_checkpoint
from diff_dist.config import (
    ARM_STUDENT,
    Config,
    apply_overrides,
    load_config,
    resolve_device,
    to_dict,
)
from diff_dist.data.download import sha256_of_file
from diff_dist.data.pusht_dataset import (
    IMAGE_MAX_VALUE,
    ReplayBuffer,
    load_replay_buffer,
)
from diff_dist.distill import student_teacher_config_mismatches
from diff_dist.logging_utils import setup_logging
from diff_dist.models.ctm import warm_start
from diff_dist.models.edm import CLIP_MAX, CLIP_MIN
from diff_dist.policy import Policy, StudentNet, build_arm_policy

logger = logging.getLogger(__name__)

GATE_JSON_NAME = "warm_start_gate.json"
GATE_REFERENCE_ARM = "T-1"
# Floating-point allowance on top of the analytic bound, in normalized units.
# Arm T-1 evaluates x - sigma ((x - D) / sigma) in float32 at |x_T| up to about
# 4 sigma_max = 320, where adjacent float32 values are 3.1e-5 apart, and a few
# such roundings accumulate; the student's own arithmetic is far more accurate.
GATE_FLOAT_TOLERANCE = 1.0e-4
# Reasons a comparison fails, as recorded in ``failure_reasons``.
FAIL_NON_FINITE = "non_finite_values"
FAIL_BOUND_EXCEEDED = "bound_exceeded"
DEFAULT_N_WINDOWS = 256
DEFAULT_BATCH_SIZE = 32

Observation = dict[str, np.ndarray]


def validation_histories(
    buffer: ReplayBuffer,
    val_episode_ids: Sequence[int],
    obs_horizon: int,
    n_windows: int,
) -> list[list[Observation]]:
    """Observation histories from the held-out demonstrations, in env format.

    Every history is ``obs_horizon`` consecutive frames of one validation
    episode (image as float32 CHW in ``[0, 1]``, raw agent position), i.e. what
    the environment would hand to a planning call. ``n_windows`` histories are
    taken evenly spaced over all such windows.
    """
    starts = buffer.episode_starts
    ends = buffer.episode_ends
    last_frames = [
        frame
        for episode in val_episode_ids
        for frame in range(starts[episode] + obs_horizon - 1, ends[episode])
    ]
    if not last_frames:
        raise ValueError("The validation episodes hold no complete history")
    if n_windows < 1:
        raise ValueError(f"n_windows must be >= 1, got {n_windows}")
    n_windows = min(n_windows, len(last_frames))
    chosen = np.linspace(0, len(last_frames) - 1, n_windows).round().astype(int)
    histories = []
    for index in chosen:
        last = last_frames[index]
        histories.append(
            [
                {
                    "image": np.moveaxis(
                        buffer.img[frame].astype(np.float32) / IMAGE_MAX_VALUE, -1, 0
                    ),
                    "agent_pos": buffer.agent_pos[frame],
                }
                for frame in range(last - obs_horizon + 1, last + 1)
            ]
        )
    return histories


@torch.no_grad()
def compare_plans(
    student_policy: Policy,
    reference_policy: Policy,
    histories: Sequence[Sequence[Observation]],
    rng: torch.Generator,
    batch_size: int,
) -> dict[str, Any]:
    """Compare the clipped plans of the warm-started student and of arm ``T-1``.

    Both policies get the same conditioning and the same noise
    ``x_T = sigma_max z``. Per coordinate, in normalized units,
    ``excess = |P_S - P_1| - (sigma_min / sigma_max) |x_T - D(x_T, sigma_max)|``
    with ``D`` the unclipped teacher denoiser.

    The gate passes only if at least one coordinate was compared, every
    coordinate is finite and no excess is above :data:`GATE_FLOAT_TOLERANCE`.
    Finiteness is checked on the *raw* sampler outputs, before the clip (which
    would turn an infinite prediction into a legal +-1), on the teacher
    denoiser and on the bound. A failed comparison is returned with
    ``passed = False`` and its ``failure_reasons``; an empty ``histories`` or a
    non-positive ``batch_size`` is a caller error and raises ``ValueError``.
    The reported maxima are taken over the finite coordinates and are ``None``
    if there is none.
    """
    if len(histories) == 0:
        raise ValueError("The gate needs at least one observation history")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    edm = reference_policy.cfg.edm
    differences: list[torch.Tensor] = []
    bounds: list[torch.Tensor] = []
    finite_masks: list[torch.Tensor] = []
    n_clipped = 0
    for offset in range(0, len(histories), batch_size):
        chunk = histories[offset : offset + batch_size]
        cond = reference_policy.encode(chunk)
        x_init = reference_policy.draw_prior(len(chunk), rng)
        raw_student = student_policy.sample(cond, x_init)
        raw_reference = reference_policy.sample(cond, x_init)
        sigma = torch.full((len(chunk),), edm.sigma_max, device=x_init.device)
        denoised = reference_policy.net.denoiser(x_init, sigma, cond)
        bound = (edm.sigma_min / edm.sigma_max) * (x_init - denoised).abs()
        difference = (
            raw_student.clamp(CLIP_MIN, CLIP_MAX)
            - raw_reference.clamp(CLIP_MIN, CLIP_MAX)
        ).abs()
        finite_masks.append(
            torch.isfinite(raw_student)
            & torch.isfinite(raw_reference)
            & torch.isfinite(denoised)
            & torch.isfinite(bound)
            & torch.isfinite(difference)
        )
        differences.append(difference)
        bounds.append(bound)
        n_clipped += int(((denoised < CLIP_MIN) | (denoised > CLIP_MAX)).sum())
    finite = torch.cat(finite_masks).flatten()
    difference = torch.cat(differences).flatten()[finite]
    bound = torch.cat(bounds).flatten()[finite]
    excess = difference - bound
    n_coordinates = finite.numel()
    n_non_finite = n_coordinates - int(finite.sum())
    n_over_tolerance = int((excess > GATE_FLOAT_TOLERANCE).sum())
    failure_reasons = []
    if n_non_finite > 0:
        failure_reasons.append(FAIL_NON_FINITE)
    if n_over_tolerance > 0:
        failure_reasons.append(FAIL_BOUND_EXCEEDED)
    any_finite = excess.numel() > 0
    return {
        "n_windows": len(histories),
        "n_coordinates": n_coordinates,
        "n_coordinates_non_finite": n_non_finite,
        "n_coordinates_with_active_clipping": n_clipped,
        "max_abs_plan_difference": float(difference.max()) if any_finite else None,
        "max_bound": float(bound.max()) if any_finite else None,
        "max_excess_over_bound": float(excess.max()) if any_finite else None,
        "float_tolerance": GATE_FLOAT_TOLERANCE,
        "n_coordinates_over_tolerance": n_over_tolerance,
        "passed": n_coordinates > 0 and not failure_reasons,
        "failure_reasons": failure_reasons,
        "units": "normalized action units",
    }


def format_maximum(value: float | None) -> str:
    """A reported maximum for the log; ``None`` means no finite coordinate."""
    return "undefined" if value is None else f"{value:.3e}"


def run_gate(
    cfg: Config, output_dir: Path, n_windows: int, batch_size: int
) -> dict[str, Any]:
    """Build the warm-started student from ``cfg`` and run the plan comparison."""
    device = resolve_device(cfg.train.device)
    teacher_path = Path(cfg.student.teacher_checkpoint)
    payload = load_checkpoint(teacher_path)
    teacher, teacher_cfg, normalizers = teacher_net_from_checkpoint(payload)
    val_episode_ids = payload["val_episode_ids"]
    teacher_epoch = payload["epoch"]
    del payload
    mismatches = student_teacher_config_mismatches(cfg, teacher_cfg)
    if mismatches:
        raise ValueError(f"The student config must equal the teacher's on {mismatches}")
    teacher.requires_grad_(False).eval()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(cfg.train.seed)
        student = StudentNet(cfg)
    deviation = warm_start(
        student.unet,
        teacher.unet,
        cfg.data.pred_horizon,
        torch.Generator().manual_seed(cfg.train.seed),
    )
    logger.info("Warm start: max |F_student - F_teacher| = %.3e", deviation)
    reference_policy = build_arm_policy(
        GATE_REFERENCE_ARM, teacher, normalizers, teacher_cfg, device
    )
    student_policy = build_arm_policy(
        ARM_STUDENT, teacher, normalizers, cfg, device, student
    )
    buffer = load_replay_buffer(cfg.data.zarr_path)
    histories = validation_histories(
        buffer, val_episode_ids, cfg.data.obs_horizon, n_windows
    )
    rng = torch.Generator(device=device).manual_seed(cfg.train.seed)
    result = compare_plans(student_policy, reference_policy, histories, rng, batch_size)
    result.update(
        {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "git_hash": git_hash(),
            "config": to_dict(cfg),
            "teacher_checkpoint": {
                "path": str(teacher_path),
                "sha256": sha256_of_file(teacher_path),
                "epoch": teacher_epoch,
            },
            "warm_start_identity_max_deviation": deviation,
            "device": device,
            "noise_seed": cfg.train.seed,
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / GATE_JSON_NAME).open("w") as handle:
        json.dump(result, handle, indent=2)
    logger.info(
        "Warm-start gate %s %s: max |P_S - P_1| = %s, max bound = %s, "
        "max excess = %s (tolerance %.1e); of %d coordinates %d are over "
        "tolerance and %d are non-finite",
        "PASSED" if result["passed"] else "FAILED",
        result["failure_reasons"],
        format_maximum(result["max_abs_plan_difference"]),
        format_maximum(result["max_bound"]),
        format_maximum(result["max_excess_over_bound"]),
        GATE_FLOAT_TOLERANCE,
        result["n_coordinates"],
        result["n_coordinates_over_tolerance"],
        result["n_coordinates_non_finite"],
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--override", action="append", default=[], help="section.key=value (repeatable)"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-windows", type=int, default=DEFAULT_N_WINDOWS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()
    setup_logging(args.output_dir / "warm_start_gate.log")
    cfg = apply_overrides(load_config(args.config), args.override)
    result = run_gate(cfg, args.output_dir, args.n_windows, args.batch_size)
    if not result["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
