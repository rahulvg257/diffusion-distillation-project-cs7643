"""Perturbation-recovery study (final Sec. 6): ``CollectSnapshots`` (final Alg. 9),
``Perturb`` (final Alg. 10), ``RecoveryStudy`` (final Alg. 11) and the
``ActionGap`` diagnostic (final Alg. 12).

Units: positions and displacements are simulator units (pixels of the 512 x 512
window), angles are radians, time is counted in control steps (10 Hz).

CLI (three sub-commands)::

    python -m diff_dist.recovery snapshots --config configs/recovery_pusht.yaml \\
        --teacher-checkpoint PATH --output-dir DIR [--reference-eval EVAL_JSON]
    python -m diff_dist.recovery study --config configs/recovery_pusht.yaml \\
        --teacher-checkpoint PATH [--student-checkpoint PATH] --snapshots DIR \\
        --arms T-H18 S-1 --timings paused live \\
        [--latency-json PATH [PATH ...]] \\
        --output-dir DIR
    python -m diff_dist.recovery action-gap --config configs/recovery_pusht.yaml \\
        --teacher-checkpoint PATH --student-checkpoint PATH --snapshots DIR \\
        --output-dir DIR
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from diff_dist.checkpoint import (
    build_manifest,
    check_teacher_reference,
    git_hash,
    load_checkpoint,
    student_net_from_checkpoint,
    teacher_net_from_checkpoint,
)
from diff_dist.config import (
    ARM_SAMPLERS,
    ARM_STUDENT,
    ARM_TEACHER_REFERENCE,
    Config,
    RecoveryConfig,
    apply_overrides,
    load_config,
    resolve_device,
    to_dict,
)
from diff_dist.data.download import sha256_of_file
from diff_dist.data.pusht_dataset import ACTION_KEY
from diff_dist.envs.pusht import PushTImageEnv, PushTState
from diff_dist.evaluate import make_eval_env
from diff_dist.latency import (
    check_control_period,
    checked_latency_measurement,
    hardware_record,
    load_latency_file,
    select_latency_file,
)
from diff_dist.logging_utils import setup_logging
from diff_dist.policy import ACTION_DIM, Policy, build_arm_policy
from diff_dist.rollout import (
    LatencyEpisodeRecord,
    PlanFn,
    rollout_with_latency,
)

logger = logging.getLogger(__name__)

SNAPSHOT_ARRAYS_NAME = "snapshots.npz"
SNAPSHOT_META_NAME = "snapshots.json"
RECOVERY_JSON_NAME = "recovery.json"
ACTION_GAP_JSON_NAME = "action_gap.json"

# Coverage is an area ratio that shapely computes from the block's two polygons.
# pymunk hands them over as a set, so their order -- and with it the last bits of
# the summed area -- can differ between simulator instances (observed: below 1e-16).
# Re-run coverage traces are therefore compared with this absolute tolerance;
# poses, commands and counts are unaffected.
COVERAGE_ATOL = 1.0e-12

TIMING_PAUSED = "paused"
TIMING_LIVE = "live"
TIMINGS = (TIMING_PAUSED, TIMING_LIVE)
PAUSED_LATENCY_STEPS = 0  # final Alg. 7: L = 0 is the paused condition

# Final Alg. 10, line 1: unit vectors (cos(k pi / 2), sin(k pi / 2)) for the
# direction index k = 0..3, written out so that they are exact.
DIRECTION_VECTORS = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
UNPERTURBED_DIRECTION = 0  # the only direction used at delta = 0 (final Alg. 11)

# Reasons a perturbation is invalid (final Alg. 10, line 3), in the order checked.
FAIL_OUTSIDE_WALLS = "outside_walls"
FAIL_PENETRATION = "penetration"
FAIL_COVERS_GOAL = "covers_goal"

# Arms compared by the action-gap diagnostic (final Alg. 12).
ARM_ONE_EVALUATION = "T-1"
ACTION_GAP_ARMS = (ARM_TEACHER_REFERENCE, ARM_STUDENT, ARM_ONE_EVALUATION)

Observation = dict[str, np.ndarray]


@dataclass
class Snapshot:
    """Simulator state ``z_s`` of a reference rollout (final Alg. 9, line 5)."""

    seed: int
    step: int
    state: PushTState
    obs_prev: Observation  # o_{t-1}
    obs_curr: Observation  # o_t
    last_action: np.ndarray  # a_last: last command sent, (2,) in simulator units
    coverage_pre: float

    @property
    def history(self) -> list[Observation]:
        """Unperturbed observation history ``(o_{t-1}, o_t)``."""
        return [self.obs_prev, self.obs_curr]


@dataclass
class Perturbation:
    """Result of final Alg. 10 for one (snapshot, displacement, direction)."""

    state: PushTState
    history: list[Observation]
    valid: bool
    failed_conditions: list[str]
    coverage_post: float
    penetration_before: float
    penetration_after: float
    collision_slop: float


@dataclass
class ArmRunner:
    """One arm of the study: its planning call and its timing conditions.

    ``latency_steps`` is the arm's measured ``L_a`` (final Alg. 8) and is needed
    only for the live condition. ``train_seed`` identifies the training run of
    the network behind the arm (final Sec. 7, limits (1)).
    """

    name: str
    plan: PlanFn
    nfe: int
    timings: tuple[str, ...]
    latency_steps: int | None = None
    train_seed: int | None = None


@dataclass
class PolicyBundle:
    """Policies of the requested arms plus the provenance of their checkpoints."""

    policies: dict[str, Policy]
    teacher_cfg: Config
    teacher_sha256: str
    teacher_record: dict[str, Any]
    student_record: dict[str, Any] | None
    train_seeds: dict[str, int]


def load_policies(
    teacher_checkpoint: Path,
    student_checkpoint: Path | None,
    arms: Sequence[str],
    device: str,
) -> PolicyBundle:
    """Build one :class:`Policy` per arm from the teacher (and student) checkpoint.

    All teacher arms share one frozen EMA teacher network; the student arm uses
    the evaluation-EMA student weights and the same teacher encoder. The student
    checkpoint must have been distilled from the supplied teacher checkpoint.
    """
    teacher_sha256 = sha256_of_file(teacher_checkpoint)
    payload = load_checkpoint(teacher_checkpoint)
    teacher, teacher_cfg, normalizers = teacher_net_from_checkpoint(payload)
    teacher_record = {
        "path": str(teacher_checkpoint),
        "sha256": teacher_sha256,
        "epoch": payload["epoch"],
        "manifest": payload["manifest"],
    }
    del payload
    train_seeds = {"teacher": teacher_cfg.train.seed}
    student = None
    student_cfg = None
    student_record = None
    if ARM_STUDENT in arms:
        if student_checkpoint is None:
            raise ValueError(f"Arm {ARM_STUDENT} needs --student-checkpoint")
        student_payload = load_checkpoint(student_checkpoint)
        check_teacher_reference(student_payload, teacher_sha256)
        student, student_cfg = student_net_from_checkpoint(student_payload)
        student_record = {
            "path": str(student_checkpoint),
            "sha256": sha256_of_file(student_checkpoint),
            "epoch": student_payload["epoch"],
            "manifest": student_payload["manifest"],
            "selection": student_payload["selection"],
        }
        train_seeds["student"] = student_cfg.train.seed
        del student_payload
    policies: dict[str, Policy] = {}
    for arm in arms:
        cfg = student_cfg if arm == ARM_STUDENT else teacher_cfg
        policies[arm] = build_arm_policy(
            arm, teacher, normalizers, cfg, device, student
        )
    return PolicyBundle(
        policies=policies,
        teacher_cfg=teacher_cfg,
        teacher_sha256=teacher_sha256,
        teacher_record=teacher_record,
        student_record=student_record,
        train_seeds=train_seeds,
    )


# ----- final Alg. 9: snapshots -----------------------------------------------------
def terminal_step_pixels(policy: Policy, trajectory: list[torch.Tensor]) -> np.ndarray:
    """Per-coordinate size, in pixels, of the teacher sampler's last step.

    The last step ``sigma_min -> 0`` of M-Alg. 5 moves the sample from
    ``trajectory[-2]`` to ``trajectory[-1]``; the difference (normalized units,
    before the final clip) is converted with the action normalizer's scale
    (final Sec. 2.2: this size is measured, not assumed).
    """
    step = (trajectory[-1] - trajectory[-2]).abs().cpu().numpy()
    return step / np.abs(policy.normalizers[ACTION_KEY].scale)


def collect_snapshots(
    policy: Policy,
    seeds: Sequence[int],
    snapshot_step: int,
    success_threshold: float,
    device: str,
    make_env: Callable[[], PushTImageEnv] = make_eval_env,
) -> tuple[list[Snapshot], dict[str, Any]]:
    """``CollectSnapshots`` (final Alg. 9) with the reference teacher arm.

    For every seed the paused rollout of M-Alg. 7 is run with the episode seed
    and the noise generator both fixed by the seed, as in M-Alg. 8, and stopped
    after ``snapshot_step`` control steps. Seeds whose coverage exceeded
    ``success_threshold`` by then are recorded as finished early and skipped.

    Returns the snapshots and a report with the per-seed reference traces, the
    seeds that finished early and the measured size of the sampler's terminal
    step (mean and maximum over all planning calls and coordinates, in pixels).
    """
    env = make_env()
    terminal_steps: list[np.ndarray] = []

    def plan_and_measure(history: Sequence[Observation], rng: torch.Generator):
        cond = policy.encode([history])
        x_init = policy.draw_prior(1, rng)
        trajectory = policy.sample(cond, x_init, return_trajectory=True)
        terminal_steps.append(terminal_step_pixels(policy, trajectory))
        return policy.to_env_units(trajectory[-1])[0]

    snapshots: list[Snapshot] = []
    finished_early: list[int] = []
    references: list[dict[str, Any]] = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        rng = torch.Generator(device=device).manual_seed(seed)
        rollout = rollout_with_latency(
            env,
            plan_and_measure,
            [obs] * policy.obs_horizon,
            policy.obs_horizon,
            policy.pred_horizon,
            policy.action_horizon,
            max_steps=snapshot_step,
            success_threshold=success_threshold,
            rng=rng,
            latency_steps=PAUSED_LATENCY_STEPS,
            nfe_per_plan=policy.nfe,
            seed=seed,
            initial_coverage=float(info["coverage"]),
        )
        record = rollout.record
        early = record.max_coverage > success_threshold
        references.append(
            {
                "seed": seed,
                "finished_early": early,
                "n_steps": record.n_steps,
                "coverage_trace": [coverage for _, coverage in record.trace],
            }
        )
        if early:
            finished_early.append(seed)
            logger.info("seed %d finished early (step %d)", seed, record.n_steps)
            continue
        snapshots.append(
            Snapshot(
                seed=seed,
                step=snapshot_step,
                state=env.get_state(),
                obs_prev=rollout.history[-2],
                obs_curr=rollout.history[-1],
                last_action=np.asarray(rollout.last_command, dtype=np.float64),
                coverage_pre=record.final_coverage,
            )
        )
    env.close()
    sizes = np.concatenate([s.reshape(-1) for s in terminal_steps])
    report = {
        "snapshot_step": snapshot_step,
        "seeds": list(seeds),
        "snapshot_seeds": [snapshot.seed for snapshot in snapshots],
        "finished_early": finished_early,
        "references": references,
        "terminal_step_pixels": {
            "n_planning_calls": len(terminal_steps),
            "mean": float(sizes.mean()),
            "max": float(sizes.max()),
        },
    }
    return snapshots, report


def compare_with_reference_eval(
    references: Sequence[dict[str, Any]], eval_json: Path
) -> list[int]:
    """Seeds whose re-run coverage trace differs from a stored ``eval.json``.

    Compares the first ``t_snap`` coverage values of every re-run reference
    rollout with the stored trace of the same seed, value for value, up to
    :data:`COVERAGE_ATOL`. Agreement is expected only on the machine and build
    that produced the stored file.
    """
    with eval_json.open("r") as handle:
        stored = {ep["seed"]: ep for ep in json.load(handle)["episodes"]}
    differing = []
    for reference in references:
        seed = reference["seed"]
        if seed not in stored:
            raise ValueError(f"Seed {seed} is missing from {eval_json}")
        trace = np.asarray(reference["coverage_trace"])
        stored_trace = np.asarray(
            [coverage for _, coverage in stored[seed]["trace"]][: len(trace)]
        )
        if stored_trace.shape != trace.shape or not np.allclose(
            stored_trace, trace, rtol=0.0, atol=COVERAGE_ATOL
        ):
            differing.append(seed)
    return differing


def save_snapshots(
    output_dir: Path, snapshots: Sequence[Snapshot], meta: dict[str, Any]
) -> None:
    """Persist snapshots as ``snapshots.npz`` plus ``snapshots.json`` metadata."""
    if not snapshots:
        raise ValueError("No snapshots to save")
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays_path = output_dir / SNAPSHOT_ARRAYS_NAME
    np.savez_compressed(
        arrays_path,
        seed=np.array([z.seed for z in snapshots], dtype=np.int64),
        step=np.array([z.step for z in snapshots], dtype=np.int64),
        pose=np.stack([z.state.pose for z in snapshots]),
        agent_velocity=np.stack([z.state.agent_velocity for z in snapshots]),
        block_velocity=np.stack([z.state.block_velocity for z in snapshots]),
        block_angular_velocity=np.array(
            [z.state.block_angular_velocity for z in snapshots], dtype=np.float64
        ),
        image=np.stack([[z.obs_prev["image"], z.obs_curr["image"]] for z in snapshots]),
        agent_pos=np.stack(
            [[z.obs_prev["agent_pos"], z.obs_curr["agent_pos"]] for z in snapshots]
        ),
        last_action=np.stack([z.last_action for z in snapshots]),
        coverage_pre=np.array([z.coverage_pre for z in snapshots], dtype=np.float64),
    )
    meta = {**meta, "arrays_sha256": sha256_of_file(arrays_path)}
    with (output_dir / SNAPSHOT_META_NAME).open("w") as handle:
        json.dump(meta, handle, indent=2)
    logger.info("Wrote %d snapshots to %s", len(snapshots), output_dir)


def load_snapshots(snapshot_dir: Path) -> tuple[list[Snapshot], dict[str, Any]]:
    """Load snapshots and their metadata; the array file's hash is verified."""
    arrays_path = snapshot_dir / SNAPSHOT_ARRAYS_NAME
    with (snapshot_dir / SNAPSHOT_META_NAME).open("r") as handle:
        meta = json.load(handle)
    actual = sha256_of_file(arrays_path)
    if actual != meta["arrays_sha256"]:
        raise ValueError(
            f"{arrays_path} has SHA-256 {actual}, but its metadata records "
            f"{meta['arrays_sha256']}"
        )
    with np.load(arrays_path) as arrays:
        snapshots = [
            Snapshot(
                seed=int(arrays["seed"][i]),
                step=int(arrays["step"][i]),
                state=PushTState(
                    pose=arrays["pose"][i].copy(),
                    agent_velocity=arrays["agent_velocity"][i].copy(),
                    block_velocity=arrays["block_velocity"][i].copy(),
                    block_angular_velocity=float(arrays["block_angular_velocity"][i]),
                ),
                obs_prev={
                    "image": arrays["image"][i, 0].copy(),
                    "agent_pos": arrays["agent_pos"][i, 0].copy(),
                },
                obs_curr={
                    "image": arrays["image"][i, 1].copy(),
                    "agent_pos": arrays["agent_pos"][i, 1].copy(),
                },
                last_action=arrays["last_action"][i].copy(),
                coverage_pre=float(arrays["coverage_pre"][i]),
            )
            for i in range(arrays["seed"].shape[0])
        ]
    return snapshots, meta


# ----- final Alg. 10: perturbation ---------------------------------------------------
def perturbed_state(
    state: PushTState, delta: float, direction: int, rotation: float
) -> PushTState:
    """Final Alg. 10, line 1: move the block by ``delta`` along direction ``k``.

    ``(x_block, y_block) += delta (cos(k pi / 2), sin(k pi / 2))`` and
    ``theta_block += rotation`` (radians); the agent pose and every stored
    velocity are unchanged.
    """
    if direction not in range(len(DIRECTION_VECTORS)):
        raise ValueError(f"direction must be 0..3, got {direction}")
    if delta < 0:
        raise ValueError(f"delta must be >= 0, got {delta}")
    unit_x, unit_y = DIRECTION_VECTORS[direction]
    pose = state.pose.copy()
    pose[2] += delta * unit_x
    pose[3] += delta * unit_y
    pose[4] += rotation
    return PushTState(
        pose=pose,
        agent_velocity=state.agent_velocity.copy(),
        block_velocity=state.block_velocity.copy(),
        block_angular_velocity=state.block_angular_velocity,
    )


def perturb(
    env: PushTImageEnv,
    snapshot: Snapshot,
    delta: float,
    direction: int,
    success_threshold: float,
    rotation: float = 0.0,
) -> Perturbation:
    """``Perturb`` (final Alg. 10): teleport the block and build the new history.

    Validity depends only on the snapshot and the perturbation. The unperturbed
    state (``delta = 0`` and ``rotation = 0``) is valid by construction. Otherwise
    the block must lie inside the walls, the perturbation may not deepen the
    agent-block penetration by more than the collision slop read from the
    physics space, and it may not itself complete the task
    (coverage ``<= success_threshold``). Penetration before and after and every
    failed condition are recorded. The physics space is rebuilt and the state
    restored with poses and velocities, without a physics step; the history is
    one frame before the bump (``o_{t-1}`` of the snapshot) and one after.
    """
    state = perturbed_state(snapshot.state, delta, direction, rotation)
    penetration_before = env.penetration_depth(snapshot.state)
    penetration_after = env.penetration_depth(state)
    collision_slop = env.collision_slop
    coverage_post = env.coverage_of_state(state)
    failed: list[str] = []
    if not (delta == 0 and rotation == 0):
        if not env.block_inside_walls(state):
            failed.append(FAIL_OUTSIDE_WALLS)
        if penetration_after > penetration_before + collision_slop:
            failed.append(FAIL_PENETRATION)
        if coverage_post > success_threshold:
            failed.append(FAIL_COVERS_GOAL)
    env.rebuild_space()
    obs_post, _ = env.set_state_full(state)
    history = [copy.deepcopy(snapshot.obs_prev), obs_post]
    return Perturbation(
        state=state,
        history=history,
        valid=not failed,
        failed_conditions=failed,
        coverage_post=coverage_post,
        penetration_before=penetration_before,
        penetration_after=penetration_after,
        collision_slop=collision_slop,
    )


def perturbation_grid(levels: Sequence[float]) -> list[tuple[int, float, int]]:
    """``(level index, delta, direction)`` of final Alg. 11, line 1.

    All four directions for a positive displacement, direction 0 only at 0.
    """
    grid = []
    for level_index, delta in enumerate(levels):
        directions = (
            range(len(DIRECTION_VECTORS)) if delta > 0 else (UNPERTURBED_DIRECTION,)
        )
        grid.extend((level_index, float(delta), k) for k in directions)
    return grid


def perturbation_record(
    snapshot: Snapshot, level_index: int, delta: float, direction: int, p: Perturbation
) -> dict[str, Any]:
    """Arm-independent record of one checked (snapshot, displacement, direction)."""
    return {
        "seed": snapshot.seed,
        "level_index": level_index,
        "delta": delta,
        "direction": direction,
        "valid": p.valid,
        "failed_conditions": p.failed_conditions,
        "penetration_before": p.penetration_before,
        "penetration_after": p.penetration_after,
        "collision_slop": p.collision_slop,
        "coverage_post": p.coverage_post,
    }


# ----- final Alg. 11: trials ---------------------------------------------------------
def trial_seed(study_seed: int, *key: int) -> int:
    """64-bit seed ``SeedSequence[study_seed, *key]`` for a torch generator.

    The first 64-bit word of the sequence's state seeds the generator, so the
    seed depends on the trial only, never on the arm.
    """
    state = np.random.SeedSequence([study_seed, *key]).generate_state(
        1, dtype=np.uint64
    )
    return int(state[0])


def run_trial(
    env: PushTImageEnv,
    snapshot: Snapshot,
    start: Perturbation,
    runner: ArmRunner,
    timing: str,
    rng: torch.Generator,
    data_cfg: Any,
    max_steps: int,
    success_threshold: float,
    stale_rule: str,
) -> LatencyEpisodeRecord:
    """One trial of final Alg. 11 (lines 4-6) from a fresh simulator state.

    The physics space is rebuilt, the full perturbed state (poses and
    velocities) restored, the start history copied and the held command reset to
    the snapshot's last command, so nothing carries over from another arm.
    """
    if timing == TIMING_PAUSED:
        latency = PAUSED_LATENCY_STEPS
    elif timing == TIMING_LIVE:
        if runner.latency_steps is None:
            raise ValueError(f"Arm {runner.name} has no measured latency steps")
        latency = runner.latency_steps
    else:
        raise ValueError(f"timing must be one of {TIMINGS}, got '{timing}'")
    env.rebuild_space()
    env.set_state_full(start.state)
    rollout = rollout_with_latency(
        env,
        runner.plan,
        copy.deepcopy(start.history),
        data_cfg.obs_horizon,
        data_cfg.pred_horizon,
        data_cfg.action_horizon,
        max_steps=max_steps,
        success_threshold=success_threshold,
        rng=rng,
        latency_steps=latency,
        stale_rule=stale_rule,
        hold_action=snapshot.last_action.copy(),
        nfe_per_plan=runner.nfe,
        init_state=start.state,
        initial_coverage=start.coverage_post,
    )
    return rollout.record


def trial_record(
    runner: ArmRunner,
    timing: str,
    snapshot: Snapshot,
    level_index: int,
    delta: float,
    direction: int,
    start: Perturbation,
    record: LatencyEpisodeRecord,
    max_steps: int,
) -> dict[str, Any]:
    """Stored fields of one trial (final Alg. 11, line 7).

    ``t_rec`` is the first step with coverage above the threshold, or
    ``max_steps`` when censored.
    """
    censored = record.success_step is None
    return {
        "arm": runner.name,
        "timing": timing,
        "latency_steps": record.latency_steps,
        "train_seed": runner.train_seed,
        "seed": snapshot.seed,
        "level_index": level_index,
        "delta": delta,
        "direction": direction,
        "success": record.success,
        "t_rec": max_steps if censored else record.success_step,
        "censored": censored,
        "cov_max": record.max_coverage,
        "cov_final": record.final_coverage,
        "cov_post": start.coverage_post,
        "n_steps": record.n_steps,
        "n_planning_calls": record.n_planning_calls,
        "n_network_evaluations": record.n_network_evaluations,
        "trace": [coverage for _, coverage in record.trace],
    }


def run_recovery_study(
    snapshots: Sequence[Snapshot],
    runners: Sequence[ArmRunner],
    recovery_cfg: RecoveryConfig,
    data_cfg: Any,
    success_threshold: float,
    stale_rule: str,
    device: str,
    make_env: Callable[[], PushTImageEnv] = make_eval_env,
) -> dict[str, Any]:
    """``RecoveryStudy`` (final Alg. 11): paired trials over snapshots and arms.

    Every (arm, timing) trial of one (snapshot, displacement, direction) starts
    from the same state, history, held command and noise-generator state
    ``Generator(SeedSequence[study_seed, snapshot seed, level index, direction])``.
    Invalid perturbations are dropped for all arms and recorded with the reason.
    Returns ``{"perturbations": [...], "trials": [...]}``.
    """
    env = make_env()
    perturbations: list[dict[str, Any]] = []
    trials: list[dict[str, Any]] = []
    grid = perturbation_grid(recovery_cfg.levels)
    for snapshot in snapshots:
        for level_index, delta, direction in grid:
            start = perturb(
                env,
                snapshot,
                delta,
                direction,
                success_threshold,
                recovery_cfg.rotation,
            )
            perturbations.append(
                perturbation_record(snapshot, level_index, delta, direction, start)
            )
            if not start.valid:
                logger.info(
                    "seed %d delta %g direction %d invalid: %s",
                    snapshot.seed,
                    delta,
                    direction,
                    start.failed_conditions,
                )
                continue
            seed = trial_seed(
                recovery_cfg.study_seed, snapshot.seed, level_index, direction
            )
            for runner in runners:
                for timing in runner.timings:
                    rng = torch.Generator(device=device).manual_seed(seed)
                    record = run_trial(
                        env,
                        snapshot,
                        start,
                        runner,
                        timing,
                        rng,
                        data_cfg,
                        recovery_cfg.max_steps,
                        success_threshold,
                        stale_rule,
                    )
                    trials.append(
                        trial_record(
                            runner,
                            timing,
                            snapshot,
                            level_index,
                            delta,
                            direction,
                            start,
                            record,
                            recovery_cfg.max_steps,
                        )
                    )
        logger.info("snapshot seed %d done (%d trials)", snapshot.seed, len(trials))
    env.close()
    return {"perturbations": perturbations, "trials": trials}


# ----- final Alg. 12: action gap -----------------------------------------------------
def executed_gap(plan_a: np.ndarray, plan_b: np.ndarray, start: int, n: int) -> float:
    """``gap(X, Y)`` of final Alg. 12, line 4, in pixels.

    Root of the mean over the ``n`` executed entries ``start .. start + n - 1`` of
    the squared Euclidean distance between the two plans' target positions.
    """
    difference = plan_a[start : start + n] - plan_b[start : start + n]
    return float(np.sqrt((difference**2).sum(axis=1).mean()))


def action_gap(
    snapshots: Sequence[Snapshot],
    policies: dict[str, Policy],
    recovery_cfg: RecoveryConfig,
    success_threshold: float,
    device: str,
    make_env: Callable[[], PushTImageEnv] = make_eval_env,
) -> dict[str, Any]:
    """``ActionGap`` (final Alg. 12): disagreement at the first decision.

    For every valid start history and ``K`` noise pairs ``(z_j, z'_j)``,
    ``j = 1..K``, from a generator seeded by
    ``(study_seed, snapshot seed, level index, direction, j)``,
    the reference teacher, the student and the one-evaluation policy plan from
    ``sigma_max z_j`` and the reference teacher also from ``sigma_max z'_j``.
    The three gaps are reported per draw, in pixels. Network calls are batched
    over ``action_gap_batch_histories`` start histories.
    """
    missing = [arm for arm in ACTION_GAP_ARMS if arm not in policies]
    if missing:
        raise ValueError(f"The action gap needs the arms {missing}")
    teacher = policies[ARM_TEACHER_REFERENCE]
    student = policies[ARM_STUDENT]
    one_eval = policies[ARM_ONE_EVALUATION]
    n_draws = recovery_cfg.action_gap_draws
    sigma_max = teacher.cfg.edm.sigma_max
    plan_shape = (teacher.pred_horizon, ACTION_DIM)
    start = teacher.obs_horizon - 1
    n_executed = teacher.action_horizon

    env = make_env()
    starts: list[dict[str, Any]] = []
    perturbations: list[dict[str, Any]] = []
    for snapshot in snapshots:
        for level_index, delta, direction in perturbation_grid(recovery_cfg.levels):
            p = perturb(
                env,
                snapshot,
                delta,
                direction,
                success_threshold,
                recovery_cfg.rotation,
            )
            perturbations.append(
                perturbation_record(snapshot, level_index, delta, direction, p)
            )
            if p.valid:
                starts.append(
                    {
                        "seed": snapshot.seed,
                        "level_index": level_index,
                        "delta": delta,
                        "direction": direction,
                        "history": p.history,
                    }
                )
    env.close()

    records: list[dict[str, Any]] = []
    batch_histories = recovery_cfg.action_gap_batch_histories
    for offset in range(0, len(starts), batch_histories):
        chunk = starts[offset : offset + batch_histories]
        noise, noise_other = [], []
        for item in chunk:
            for j in range(1, n_draws + 1):
                rng = torch.Generator(device=device).manual_seed(
                    trial_seed(
                        recovery_cfg.study_seed,
                        item["seed"],
                        item["level_index"],
                        item["direction"],
                        j,
                    )
                )
                noise.append(torch.randn(plan_shape, generator=rng, device=device))
                noise_other.append(
                    torch.randn(plan_shape, generator=rng, device=device)
                )
        x_init = sigma_max * torch.stack(noise)
        x_other = sigma_max * torch.stack(noise_other)
        # One conditioning vector per history (all three arms share the frozen
        # teacher encoder), repeated for its K draws.
        cond = teacher.encode([item["history"] for item in chunk])
        cond = cond.repeat_interleave(n_draws, dim=0)
        plan_teacher = teacher.to_env_units(teacher.sample(cond, x_init))
        plan_student = student.to_env_units(student.sample(cond, x_init))
        plan_one_eval = one_eval.to_env_units(one_eval.sample(cond, x_init))
        plan_teacher_other = teacher.to_env_units(teacher.sample(cond, x_other))
        for i, item in enumerate(chunk):
            for j in range(1, n_draws + 1):
                row = i * n_draws + (j - 1)
                reference = plan_teacher[row]
                records.append(
                    {
                        "seed": item["seed"],
                        "level_index": item["level_index"],
                        "delta": item["delta"],
                        "direction": item["direction"],
                        "draw": j,
                        "gap_student_teacher": executed_gap(
                            plan_student[row], reference, start, n_executed
                        ),
                        "gap_one_eval_teacher": executed_gap(
                            plan_one_eval[row], reference, start, n_executed
                        ),
                        "gap_teacher_teacher": executed_gap(
                            plan_teacher_other[row], reference, start, n_executed
                        ),
                    }
                )
        logger.info("action gap: %d / %d histories", offset + len(chunk), len(starts))
    return {"perturbations": perturbations, "gaps": records}


# ----- command line ------------------------------------------------------------------
def snapshot_seeds(recovery_cfg: RecoveryConfig) -> list[int]:
    start = recovery_cfg.snapshot_seed_start
    return [start + i for i in range(recovery_cfg.n_snapshot_seeds)]


def provenance(study_cfg: Config, bundle: PolicyBundle, device: str) -> dict[str, Any]:
    """Entries shared by every JSON output of this module."""
    return {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_hash": git_hash(),
        "config": to_dict(study_cfg),
        "teacher_config": to_dict(bundle.teacher_cfg),
        "teacher_checkpoint": bundle.teacher_record,
        "student_checkpoint": bundle.student_record,
        "train_seeds": bundle.train_seeds,
        "device": device,
        "manifest": build_manifest(bundle.teacher_cfg.data.zarr_path, device),
    }


def check_snapshot_teacher(meta: dict[str, Any], bundle: PolicyBundle) -> None:
    recorded = meta["teacher_checkpoint"]["sha256"]
    if recorded != bundle.teacher_sha256:
        raise ValueError(
            f"Snapshots were collected with teacher {recorded}, not with the "
            f"supplied checkpoint {bundle.teacher_sha256}"
        )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)
    logger.info("Wrote %s", path)


def command_snapshots(args: argparse.Namespace, study_cfg: Config, device: str) -> None:
    bundle = load_policies(
        args.teacher_checkpoint, None, [ARM_TEACHER_REFERENCE], device
    )
    policy = bundle.policies[ARM_TEACHER_REFERENCE]
    recovery_cfg = study_cfg.recovery
    snapshots, report = collect_snapshots(
        policy,
        snapshot_seeds(recovery_cfg),
        recovery_cfg.snapshot_step,
        bundle.teacher_cfg.eval.success_threshold,
        device,
    )
    logger.info(
        "%d snapshots, %d finished early; terminal sampler step: mean %.4f px, "
        "max %.4f px",
        len(snapshots),
        len(report["finished_early"]),
        report["terminal_step_pixels"]["mean"],
        report["terminal_step_pixels"]["max"],
    )
    if args.reference_eval is not None:
        differing = compare_with_reference_eval(
            report["references"], args.reference_eval
        )
        if differing:
            raise ValueError(
                f"Re-run reference rollouts differ from {args.reference_eval} "
                f"for seeds {differing}"
            )
        report["reference_eval"] = {"path": str(args.reference_eval), "equal": True}
    save_snapshots(
        args.output_dir,
        snapshots,
        {
            **provenance(study_cfg, bundle, device),
            "arm": ARM_TEACHER_REFERENCE,
            **report,
        },
    )


def command_study(args: argparse.Namespace, study_cfg: Config, device: str) -> None:
    recovery_cfg = study_cfg.recovery
    for arm in args.arms:
        if arm not in recovery_cfg.arms:
            raise ValueError(f"Arm {arm} is not listed in recovery.arms")
    snapshots, meta = load_snapshots(args.snapshots)
    bundle = load_policies(
        args.teacher_checkpoint, args.student_checkpoint, args.arms, device
    )
    check_snapshot_teacher(meta, bundle)
    latency_files = [(path, load_latency_file(path)) for path in args.latency_json]
    study_hardware = hardware_record(device)
    measurements: dict[str, dict[str, Any]] = {}
    runners = []
    for arm in args.arms:
        # Final Table 1: only the arms of recovery.live_arms have a live cell.
        timings = tuple(
            timing
            for timing in args.timings
            if timing == TIMING_PAUSED or arm in recovery_cfg.live_arms
        )
        if not timings:
            raise ValueError(
                f"Arm {arm} has no timing condition to run: it is not in "
                f"recovery.live_arms and only {args.timings} were requested"
            )
        logger.info("Arm %s runs the timing conditions %s", arm, list(timings))
        policy = bundle.policies[arm]
        latency_steps = None
        if TIMING_LIVE in timings:
            # Exactly one of the supplied files measures the arm, and its stored
            # L is used only if the measurement belongs to this study: control
            # period, checkpoints, sampler and device (final Sec. 5, Alg. 8).
            # The primary H2 contrast depends on it.
            latency_source, latency_payload = select_latency_file(arm, latency_files)
            check_control_period(study_cfg.latency.control_period_s)
            measurements[arm] = checked_latency_measurement(
                latency_payload,
                latency_source,
                arm,
                control_period_s=study_cfg.latency.control_period_s,
                teacher_sha256=bundle.teacher_sha256,
                student_sha256=(
                    bundle.student_record["sha256"] if arm == ARM_STUDENT else None
                ),
                sampler_kind=policy.sampler_kind,
                num_steps=policy.num_steps,
                nfe=policy.nfe,
                hardware=study_hardware,
                snapshots_sha256=meta["arrays_sha256"],
            )
            latency_steps = measurements[arm]["latency_steps"]
            if not measurements[arm]["same_snapshots_as_study"]:
                logger.warning(
                    "The latency of %s was measured on the histories of another "
                    "snapshot file (%s); recorded, not an error",
                    arm,
                    measurements[arm]["snapshots_sha256"],
                )
        runners.append(
            ArmRunner(
                name=arm,
                plan=policy.plan,
                nfe=policy.nfe,
                timings=timings,
                latency_steps=latency_steps,
                train_seed=bundle.train_seeds[
                    "student" if arm == ARM_STUDENT else "teacher"
                ],
            )
        )
    result = run_recovery_study(
        snapshots,
        runners,
        recovery_cfg,
        bundle.teacher_cfg.data,
        bundle.teacher_cfg.eval.success_threshold,
        study_cfg.latency.stale_rule,
        device,
    )
    write_json(
        args.output_dir / RECOVERY_JSON_NAME,
        {
            **provenance(study_cfg, bundle, device),
            "snapshots": {
                "path": str(args.snapshots),
                "sha256": meta["arrays_sha256"],
                "seeds": [snapshot.seed for snapshot in snapshots],
                "step": recovery_cfg.snapshot_step,
            },
            "arms": [
                {
                    "name": runner.name,
                    "sampler_kind": ARM_SAMPLERS[runner.name][0],
                    "num_steps": ARM_SAMPLERS[runner.name][1],
                    "nfe": runner.nfe,
                    "timings": list(runner.timings),
                    "latency_steps": runner.latency_steps,
                    "latency_measurement": measurements.get(runner.name),
                }
                for runner in runners
            ],
            "hardware": study_hardware,
            "stale_rule": study_cfg.latency.stale_rule,
            **result,
        },
    )


def command_action_gap(
    args: argparse.Namespace, study_cfg: Config, device: str
) -> None:
    snapshots, meta = load_snapshots(args.snapshots)
    bundle = load_policies(
        args.teacher_checkpoint, args.student_checkpoint, ACTION_GAP_ARMS, device
    )
    check_snapshot_teacher(meta, bundle)
    result = action_gap(
        snapshots,
        bundle.policies,
        study_cfg.recovery,
        bundle.teacher_cfg.eval.success_threshold,
        device,
    )
    write_json(
        args.output_dir / ACTION_GAP_JSON_NAME,
        {
            **provenance(study_cfg, bundle, device),
            "snapshots": {
                "path": str(args.snapshots),
                "sha256": meta["arrays_sha256"],
                "seeds": [snapshot.seed for snapshot in snapshots],
            },
            "arms": list(ACTION_GAP_ARMS),
            "n_draws": study_cfg.recovery.action_gap_draws,
            **result,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("snapshots", "study", "action-gap"):
        sub = commands.add_parser(name)
        sub.add_argument("--config", type=Path, required=True)
        sub.add_argument(
            "--override",
            action="append",
            default=[],
            help="section.key=value (repeatable)",
        )
        sub.add_argument("--teacher-checkpoint", type=Path, required=True)
        sub.add_argument("--output-dir", type=Path, required=True)
        sub.add_argument("--device", default="auto")
        if name == "snapshots":
            sub.add_argument(
                "--reference-eval",
                type=Path,
                default=None,
                help="Stored eval.json whose traces the re-run rollouts must equal",
            )
            continue
        sub.add_argument("--snapshots", type=Path, required=True)
        sub.add_argument(
            "--student-checkpoint",
            type=Path,
            default=None,
            required=name == "action-gap",
        )
        if name == "study":
            sub.add_argument(
                "--arms", nargs="+", required=True, choices=sorted(ARM_SAMPLERS)
            )
            sub.add_argument(
                "--timings", nargs="+", default=[TIMING_PAUSED], choices=TIMINGS
            )
            sub.add_argument(
                "--latency-json",
                type=Path,
                nargs="+",
                default=[],
                help="latency.json file(s); each live arm in exactly one of them",
            )
    args = parser.parse_args()
    setup_logging(args.output_dir / f"recovery_{args.command}.log")
    study_cfg = apply_overrides(load_config(args.config), args.override)
    device = resolve_device(args.device)
    handlers = {
        "snapshots": command_snapshots,
        "study": command_study,
        "action-gap": command_action_gap,
    }
    handlers[args.command](args, study_cfg, device)


if __name__ == "__main__":
    main()
