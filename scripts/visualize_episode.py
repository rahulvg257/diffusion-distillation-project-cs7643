"""Render one evaluation episode as a report figure: filmstrip plus coverage curve.

The episode is re-run exactly as ``diff_dist.evaluate`` ran it (same checkpoint,
EMA weights, seed, Heun step count and per-episode noise generator), so on the
same device it reproduces the trajectory behind the numbers in ``eval.json``.
The simulator state is recorded at every control step and replayed through a
second environment that renders at a higher resolution than the 96 px policy
input; the policy never sees the replay. Optionally writes a GIF of the episode.

CLI (run from the repo root)::

    uv run python scripts/visualize_episode.py --checkpoint PATH \\
        (--seed S | --eval-json PATH) [--num-steps N] [--n-frames K] \\
        [--render-size PX] [--device DEV] [--gif PATH] --output FIG.pdf

With ``--eval-json`` the successful episode with the median success step is
chosen, and the re-run is checked against that record; a mismatch is an error
unless ``--allow-mismatch`` is given (re-running on a different device can
drift in this contact-rich simulator).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
from pathlib import Path
from typing import Sequence

# pygame must never open a window; set before the environment module is imported.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from diff_dist.checkpoint import (  # noqa: E402
    git_hash,
    load_checkpoint,
    policy_from_checkpoint,
)
from diff_dist.config import resolve_device  # noqa: E402
from diff_dist.envs.pusht import PushTImageEnv  # noqa: E402
from diff_dist.logging_utils import setup_logging  # noqa: E402
from diff_dist.rollout import EpisodeRecord, rollout_episode  # noqa: E402

logger = logging.getLogger(__name__)

# Push-T simulator canvas is 512 x 512 world units; actions and poses live there.
WORLD_SIZE = 512.0
DEFAULT_RENDER_SIZE = 512
DEFAULT_N_FRAMES = 6
GIF_FPS = 10  # the environment's control rate, so the GIF plays in real time
COVERAGE_TOLERANCE = 1e-3  # re-run must match eval.json to this on max coverage
FIGURE_DPI = 200
PLAN_COLOR = "tab:red"
SUPTITLE_Y = 1.06  # lift the title clear of the per-frame step labels
# Font sizes in points; the figure is typeset at roughly half its width in the
# report, so these are about twice what would look right on screen.
TITLE_FONTSIZE = 16
FRAME_LABEL_FONTSIZE = 14
AXIS_LABEL_FONTSIZE = 14
TICK_FONTSIZE = 12
CURVE_LEGEND_FONTSIZE = 12


class RecordingEnv(PushTImageEnv):
    """Evaluation environment that records the pose after reset and every step.

    ``poses[k]`` is ``(agent_x, agent_y, block_x, block_y, block_angle)`` after
    control step ``k`` (``k = 0`` is the reset state).
    """

    def __init__(self) -> None:
        # DP evaluates with legacy=True (block position assigned before its angle).
        super().__init__(legacy=True)
        self.poses: list[np.ndarray] = []

    @staticmethod
    def _pose_from_info(info: dict) -> np.ndarray:
        return np.concatenate([info["pos_agent"], info["block_pose"]]).astype(
            np.float64
        )

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.poses = [self._pose_from_info(info)]
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self.poses.append(self._pose_from_info(info))
        return obs, reward, terminated, truncated, info

    @property
    def current_step(self) -> int:
        return len(self.poses) - 1


def select_median_success(eval_json: Path) -> dict:
    """Return the successful episode record whose success step is the median."""
    episodes = json.loads(eval_json.read_text())["episodes"]
    successes = sorted(
        (e for e in episodes if e["success"]), key=lambda e: e["success_step"]
    )
    if not successes:
        raise ValueError(f"No successful episode in {eval_json}")
    lower_median = successes[(len(successes) - 1) // 2]
    logger.info(
        "Selected seed %d (success step %d, median of %d successes)",
        lower_median["seed"],
        lower_median["success_step"],
        len(successes),
    )
    return lower_median


def verify_against_record(record: EpisodeRecord, reference: dict) -> list[str]:
    """Compare the re-run with the eval.json record; return the mismatches."""
    mismatches = []
    if abs(record.max_coverage - reference["max_coverage"]) > COVERAGE_TOLERANCE:
        mismatches.append(
            f"max_coverage {record.max_coverage:.4f} vs {reference['max_coverage']:.4f}"
        )
    if record.n_steps != reference["n_steps"]:
        mismatches.append(f"n_steps {record.n_steps} vs {reference['n_steps']}")
    if record.success_step != reference["success_step"]:
        mismatches.append(
            f"success_step {record.success_step} vs {reference['success_step']}"
        )
    return mismatches


def replay_frames(poses: Sequence[np.ndarray], render_size: int) -> list[np.ndarray]:
    """Render every recorded pose at ``render_size`` px with a fresh environment."""
    env = PushTImageEnv(legacy=True, render_size=render_size)
    frames = []
    for pose in poses:
        env.set_state_exact(pose)
        frames.append(np.array(env.render()))
    env.close()
    return frames


def frame_steps(last_step: int, n_frames: int) -> np.ndarray:
    """Evenly spaced control steps from 0 to ``last_step`` inclusive, deduplicated."""
    return np.unique(np.linspace(0, last_step, n_frames).round().astype(int))


def plan_active_at(plans: Sequence[tuple[int, np.ndarray]], step: int) -> np.ndarray:
    """Executed action chunk issued at the latest replanning step <= ``step``."""
    active = [plan for issued_at, plan in plans if issued_at <= step]
    return active[-1]


def draw_figure(
    frames: Sequence[np.ndarray],
    plans: Sequence[tuple[int, np.ndarray]],
    trace: Sequence[tuple[int, float]],
    steps: np.ndarray,
    success_threshold: float,
    render_size: int,
    title: str,
    output: Path,
) -> None:
    """Filmstrip of ``frames[steps]`` with the executed action chunk, over the coverage curve."""
    n = len(steps)
    fig = plt.figure(figsize=(2.2 * n, 2.2 + 2.0))
    grid = fig.add_gridspec(2, n, height_ratios=[2.2, 1.6], hspace=0.35, wspace=0.08)
    scale = render_size / WORLD_SIZE
    coverage_at = {0: 0.0, **{step: cov for step, cov in trace}}

    # The action-chunk legend entry is shared with the coverage axes below so it
    # does not cover part of the first frame.
    chunk_handle = None
    for col, step in enumerate(steps):
        ax = fig.add_subplot(grid[0, col])
        ax.imshow(frames[step])
        chunk = plan_active_at(plans, step) * scale
        (chunk_handle,) = ax.plot(
            chunk[:, 0],
            chunk[:, 1],
            linestyle=":",
            marker=".",
            markersize=3,
            linewidth=1.0,
            color=PLAN_COLOR,
            label="executed action chunk",
        )
        ax.set_title(
            f"t = {step}\ncoverage {coverage_at[step]:.2f}",
            fontsize=FRAME_LABEL_FONTSIZE,
        )
        ax.set_xlim(0, render_size)
        ax.set_ylim(render_size, 0)
        ax.set_axis_off()

    ax = fig.add_subplot(grid[1, :])
    trace_steps = [0] + [step for step, _ in trace]
    trace_cov = [0.0] + [cov for _, cov in trace]
    ax.plot(trace_steps, trace_cov, color="black", linewidth=1.2)
    ax.axhline(
        success_threshold,
        color="tab:green",
        linestyle="--",
        linewidth=0.9,
        label=f"success threshold ({success_threshold:.2f})",
    )
    for step in steps:
        ax.axvline(step, color="0.75", linewidth=0.7)
    ax.set_xlim(0, trace_steps[-1])
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("control step", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("target coverage", fontsize=AXIS_LABEL_FONTSIZE)
    ax.tick_params(labelsize=TICK_FONTSIZE)
    ax.legend(
        handles=[*ax.get_legend_handles_labels()[0], chunk_handle],
        loc="lower right",
        fontsize=CURVE_LEGEND_FONTSIZE,
        frameon=False,
    )
    fig.suptitle(title, fontsize=TITLE_FONTSIZE, y=SUPTITLE_Y)
    fig.savefig(output, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def write_gif(frames: Sequence[np.ndarray], output: Path) -> None:
    images = [Image.fromarray(frame) for frame in frames]
    images[0].save(
        output,
        save_all=True,
        append_images=images[1:],
        duration=int(1000 / GIF_FPS),
        loop=0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed", type=int, help="Episode seed to re-run")
    source.add_argument(
        "--eval-json",
        type=Path,
        help="Pick the median-success-step successful episode of this evaluation",
    )
    parser.add_argument("--num-steps", type=int, default=None, help="Heun steps N")
    parser.add_argument(
        "--no-clip-denoised",
        action="store_true",
        help="Match an eval run without clipping",
    )
    parser.add_argument("--n-frames", type=int, default=DEFAULT_N_FRAMES)
    parser.add_argument("--render-size", type=int, default=DEFAULT_RENDER_SIZE)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gif", type=Path, default=None, help="Optional GIF path")
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Only warn if the re-run differs from the eval.json record",
    )
    parser.add_argument("--output", type=Path, required=True, help=".pdf or .png")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(args.output.with_suffix(".log"))
    device = resolve_device(args.device)

    reference = None
    if args.eval_json is not None:
        reference = select_median_success(args.eval_json)
        seed = int(reference["seed"])
    else:
        seed = args.seed

    payload = load_checkpoint(args.checkpoint)
    policy, cfg, _ = policy_from_checkpoint(
        payload,
        device,
        num_steps=args.num_steps,
        clip_denoised=False if args.no_clip_denoised else None,
    )
    logger.info(
        "Checkpoint %s (epoch %s), seed %d, N=%d, clip_denoised=%s, device %s",
        args.checkpoint,
        payload["epoch"],
        seed,
        policy.num_steps,
        policy.clip_denoised,
        device,
    )

    env = RecordingEnv()
    plans: list[tuple[int, np.ndarray]] = []

    def act_recorded(history, rng):
        plan = policy.act(history, rng)
        plans.append((env.current_step, plan))
        return plan

    rng = torch.Generator(device=device).manual_seed(seed)
    record = rollout_episode(
        env,
        act_recorded,
        obs_horizon=cfg.data.obs_horizon,
        max_steps=cfg.eval.max_steps,
        success_threshold=cfg.eval.success_threshold,
        rng=rng,
        seed=seed,
    )
    env.close()
    logger.info(
        "Re-run: success=%s max_cov=%.3f final_cov=%.3f success_step=%s steps=%d",
        record.success,
        record.max_coverage,
        record.final_coverage,
        record.success_step,
        record.n_steps,
    )

    if reference is not None:
        mismatches = verify_against_record(record, reference)
        if mismatches:
            message = "Re-run differs from eval.json: " + "; ".join(mismatches)
            if not args.allow_mismatch:
                raise RuntimeError(message + " (pass --allow-mismatch to continue)")
            logger.warning(message)

    frames = replay_frames(env.poses, args.render_size)
    last_step = (
        record.success_step if record.success_step is not None else record.n_steps
    )
    steps = frame_steps(last_step, args.n_frames)
    title = (
        f"Push-T, seed {seed}, epoch {payload['epoch']}, Heun N={policy.num_steps}: "
        f"{'success' if record.success else 'failure'} "
        f"(max coverage {record.max_coverage:.2f})"
    )
    draw_figure(
        frames,
        plans,
        record.trace,
        steps,
        cfg.eval.success_threshold,
        args.render_size,
        title,
        args.output,
    )
    logger.info("Wrote %s", args.output)
    if args.gif is not None:
        write_gif(frames, args.gif)
        logger.info("Wrote %s", args.gif)

    provenance = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_hash": git_hash(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": payload["epoch"],
        "seed": seed,
        "selected_from": str(args.eval_json) if args.eval_json else None,
        "num_steps": policy.num_steps,
        "clip_denoised": policy.clip_denoised,
        "device": device,
        "render_size": args.render_size,
        "frame_steps": [int(s) for s in steps],
        "episode": record.to_dict(),
    }
    args.output.with_suffix(".json").write_text(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
