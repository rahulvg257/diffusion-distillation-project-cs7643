"""Save animated GIFs of a checkpoint playing Push-T.

Example: python -m diff_dist.visualize --checkpoint best.pt --n-episodes 2
"""

import argparse
from pathlib import Path

import torch
from PIL import Image

from diff_dist.checkpoint import load_checkpoint, policy_from_checkpoint
from diff_dist.config import resolve_device
from diff_dist.evaluate import make_eval_env, seed_list
from diff_dist.logging_utils import setup_logging
from diff_dist.rollout import rollout_episode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--n-episodes", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/videos"))
    args = parser.parse_args()
    if args.n_episodes < 1:
        parser.error("--n-episodes must be positive")
    setup_logging(args.output_dir / "visualize.log")
    device = resolve_device(args.device)
    payload = load_checkpoint(args.checkpoint)
    policy, cfg, _ = policy_from_checkpoint(payload, device)
    del payload  # Release optimizer and raw-model tensors before rendering.
    env = make_eval_env()
    try:
        for seed in seed_list(cfg, "test", args.n_episodes):
            frames = []

            def capture(frame):
                frames.append(
                    Image.fromarray(frame).resize((384, 384), Image.Resampling.NEAREST)
                )

            record = rollout_episode(
                env,
                policy.act,
                cfg.data.obs_horizon,
                cfg.eval.max_steps,
                cfg.eval.success_threshold,
                torch.Generator(device=device).manual_seed(seed),
                seed=seed,
                on_frame=capture,
            )
            path = args.output_dir / f"episode_{seed}.gif"
            frames[0].save(
                path,
                save_all=True,
                append_images=frames[1:],
                duration=round(1000 / env.metadata["render_fps"]),
                loop=0,
            )
            print(
                f"Saved {path} (success={record.success}, coverage={record.max_coverage:.3f})"
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
