"""Evaluate a policy over fixed seeds: success rate, coverage, DP-compatible
``mean_max_reward`` and bootstrap confidence intervals (Alg. 7).

CLI: ``python -m diff_dist.evaluate --checkpoint PATH [--seed-set test|val]
[--num-steps N] [--n-episodes K] [--output-dir DIR] [--device DEV]``.

Final stage: ``--sampler-kind euler`` evaluates the Euler arms (final Alg. 6) and
``--student-checkpoint PATH`` the one-step student (final Alg. 5) with the
teacher checkpoint it was distilled from given as ``--checkpoint``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from diff_dist.checkpoint import (
    check_teacher_reference,
    git_hash,
    load_checkpoint,
    policy_from_checkpoint,
    student_net_from_checkpoint,
    teacher_net_from_checkpoint,
)
from diff_dist.config import (
    SAMPLER_KINDS,
    SAMPLER_STUDENT,
    Config,
    resolve_device,
    to_dict,
)
from diff_dist.data.download import sha256_of_file
from diff_dist.envs.pusht import PushTImageEnv
from diff_dist.logging_utils import setup_logging
from diff_dist.policy import Policy
from diff_dist.rollout import ActFn, EpisodeRecord, rollout_episode

logger = logging.getLogger(__name__)

EVAL_JSON_NAME = "eval.json"
CI_LOWER_PERCENTILE = 2.5
CI_UPPER_PERCENTILE = 97.5
SEED_SETS = ("test", "val")


def make_eval_env() -> PushTImageEnv:
    """DP evaluates with ``legacy_test=True``."""
    return PushTImageEnv(legacy=True)


def seed_list(cfg: Config, seed_set: str, n_episodes: int | None = None) -> list[int]:
    if seed_set == "test":
        start, count = cfg.eval.test_seed_start, cfg.eval.n_test
    elif seed_set == "val":
        start, count = cfg.eval.val_seed_start, cfg.eval.n_val
    else:
        raise ValueError(f"seed_set must be one of {SEED_SETS}, got '{seed_set}'")
    if n_episodes is not None:
        count = n_episodes
    return [start + i for i in range(count)]


def bootstrap_ci(
    values: np.ndarray, n_samples: int, rng: np.random.Generator
) -> tuple[float, float]:
    """Percentile bootstrap 95% CI of the mean of ``values``."""
    n = values.shape[0]
    index = rng.integers(0, n, size=(n_samples, n))
    means = values[index].mean(axis=1)
    lower, upper = np.percentile(means, [CI_LOWER_PERCENTILE, CI_UPPER_PERCENTILE])
    return float(lower), float(upper)


def summarize(
    records: Sequence[EpisodeRecord], bootstrap_samples: int, bootstrap_seed: int
) -> dict[str, Any]:
    """Aggregate per-episode records (Alg. 7, lines 4-6)."""
    if not records:
        raise ValueError("No episode records to summarize")
    success = np.array([r.success for r in records], dtype=np.float64)
    max_cov = np.array([r.max_coverage for r in records], dtype=np.float64)
    final_cov = np.array([r.final_coverage for r in records], dtype=np.float64)
    max_reward = np.array([r.max_reward for r in records], dtype=np.float64)
    success_steps = [r.success_step for r in records if r.success_step is not None]
    rng = np.random.default_rng(bootstrap_seed)
    return {
        "n_episodes": len(records),
        "n_success": int(success.sum()),
        "success_rate": float(success.mean()),
        "success_rate_std": float(success.std()),
        "success_rate_ci95": bootstrap_ci(success, bootstrap_samples, rng),
        "mean_max_coverage": float(max_cov.mean()),
        "max_coverage_std": float(max_cov.std()),
        "mean_final_coverage": float(final_cov.mean()),
        "final_coverage_std": float(final_cov.std()),
        "mean_max_reward": float(max_reward.mean()),
        "max_reward_std": float(max_reward.std()),
        "mean_max_reward_ci95": bootstrap_ci(max_reward, bootstrap_samples, rng),
        "median_success_step": (
            float(np.median(success_steps)) if success_steps else None
        ),
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
    }


def evaluate_policy(
    act: ActFn,
    seeds: Sequence[int],
    cfg: Config,
    device: str,
    make_env: Callable[[], PushTImageEnv] = make_eval_env,
) -> tuple[list[EpisodeRecord], dict[str, Any]]:
    """Roll out every seed with env seed and noise generator both fixed by the seed."""
    env = make_env()
    records: list[EpisodeRecord] = []
    for i, seed in enumerate(seeds):
        rng = torch.Generator(device=device).manual_seed(seed)
        record = rollout_episode(
            env,
            act,
            obs_horizon=cfg.data.obs_horizon,
            max_steps=cfg.eval.max_steps,
            success_threshold=cfg.eval.success_threshold,
            rng=rng,
            seed=seed,
        )
        records.append(record)
        logger.info(
            "episode %d/%d seed=%d success=%s max_cov=%.3f final_cov=%.3f steps=%d",
            i + 1,
            len(seeds),
            seed,
            record.success,
            record.max_coverage,
            record.final_coverage,
            record.n_steps,
        )
    env.close()
    summary = summarize(records, cfg.eval.bootstrap_samples, cfg.eval.bootstrap_seed)
    logger.info(
        "summary: success_rate=%.3f mean_max_reward=%.3f mean_max_cov=%.3f "
        "mean_final_cov=%.3f",
        summary["success_rate"],
        summary["mean_max_reward"],
        summary["mean_max_coverage"],
        summary["mean_final_coverage"],
    )
    return records, summary


def write_eval_json(
    output_dir: Path,
    cfg: Config,
    checkpoint_path: str | None,
    manifest: dict[str, Any],
    evaluation: dict[str, Any],
    records: Sequence[EpisodeRecord],
    summary: dict[str, Any],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / EVAL_JSON_NAME
    payload = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_hash": git_hash(),
        "config": to_dict(cfg),
        "checkpoint_path": checkpoint_path,
        "manifest": manifest,
        "evaluation": evaluation,
        "episodes": [r.to_dict() for r in records],
        "summary": summary,
    }
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)
    logger.info("Wrote %s", path)
    return path


def run_evaluation(
    checkpoint_path: Path,
    seed_set: str,
    output_dir: Path,
    device: str,
    num_steps: int | None = None,
    n_episodes: int | None = None,
    clip_denoised: bool | None = None,
    sampler_kind: str | None = None,
    student_checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate one checkpoint on a fixed seed set and write ``eval.json``.

    ``checkpoint_path`` is always a teacher checkpoint. With
    ``student_checkpoint_path`` the one-step student distilled from it is
    evaluated (EMA weights, the teacher's frozen encoder); otherwise the teacher
    with the Heun or Euler sampler selected by ``sampler_kind``.
    """
    payload = load_checkpoint(checkpoint_path)
    evaluated_path = checkpoint_path
    extra: dict[str, Any] = {}
    if student_checkpoint_path is not None:
        if sampler_kind not in (None, SAMPLER_STUDENT):
            raise ValueError(
                "A student checkpoint is evaluated with the student sampler"
            )
        student_payload = load_checkpoint(student_checkpoint_path)
        teacher_sha256 = sha256_of_file(checkpoint_path)
        check_teacher_reference(student_payload, teacher_sha256)
        teacher, _, normalizers = teacher_net_from_checkpoint(payload)
        student, cfg = student_net_from_checkpoint(student_payload)
        policy = Policy(
            teacher,
            normalizers,
            cfg,
            device,
            clip_denoised=clip_denoised,
            sampler_kind=SAMPLER_STUDENT,
            student=student,
        )
        extra["teacher_checkpoint"] = {
            "path": str(checkpoint_path),
            "sha256": teacher_sha256,
        }
        payload = student_payload
        evaluated_path = student_checkpoint_path
    else:
        if sampler_kind == SAMPLER_STUDENT:
            raise ValueError("The student sampler needs --student-checkpoint")
        policy, cfg, _ = policy_from_checkpoint(
            payload,
            device,
            num_steps=num_steps,
            clip_denoised=clip_denoised,
            sampler_kind=sampler_kind,
        )
    seeds = seed_list(cfg, seed_set, n_episodes)
    logger.info(
        "Evaluating %s on %d %s seeds, sampler %s, N=%d steps (%d NFE), "
        "clip_denoised=%s, device=%s",
        evaluated_path,
        len(seeds),
        seed_set,
        policy.sampler_kind,
        policy.num_steps,
        policy.nfe,
        policy.clip_denoised,
        device,
    )
    records, summary = evaluate_policy(policy.act, seeds, cfg, device)
    evaluation = {
        "seed_set": seed_set,
        "seeds": seeds,
        "sampler_kind": policy.sampler_kind,
        "num_steps": policy.num_steps,
        "nfe": policy.nfe,
        "clip_denoised": policy.clip_denoised,
        "max_steps": cfg.eval.max_steps,
        "device": device,
        "weights": "ema",
        "checkpoint_epoch": payload["epoch"],
        **extra,
    }
    write_eval_json(
        output_dir,
        cfg,
        str(evaluated_path),
        payload["manifest"],
        evaluation,
        records,
        summary,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed-set", choices=SEED_SETS, default="test")
    parser.add_argument("--num-steps", type=int, default=None, help="Sampler steps N")
    parser.add_argument(
        "--sampler-kind",
        choices=SAMPLER_KINDS,
        default=None,
        help="Sampler of the planning call (default: the checkpoint config's)",
    )
    parser.add_argument(
        "--student-checkpoint",
        type=Path,
        default=None,
        help="Evaluate this student; --checkpoint is the teacher it was distilled from",
    )
    parser.add_argument("--n-episodes", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--no-clip-denoised",
        action="store_true",
        help="Disable per-evaluation denoiser clipping (pure ODE, final clip only)",
    )
    args = parser.parse_args()
    setup_logging(args.output_dir / "evaluate.log")
    device = resolve_device(args.device)
    run_evaluation(
        args.checkpoint,
        args.seed_set,
        args.output_dir,
        device,
        num_steps=args.num_steps,
        n_episodes=args.n_episodes,
        clip_denoised=False if args.no_clip_denoised else None,
        sampler_kind=args.sampler_kind,
        student_checkpoint_path=args.student_checkpoint,
    )


if __name__ == "__main__":
    main()
