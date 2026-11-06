"""Receding-horizon rollout of one episode with the simulator paused during
inference (Alg. 8). Accepts either an episode seed or an externally supplied
initial state plus observation history (the entry point for Alg. 9).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Callable, Protocol, Sequence

import numpy as np
import torch

from diff_dist.envs.pusht.pusht_env import PushTState
from diff_dist.envs.pusht.pusht_image_env import PushTImageEnv


class ActFn(Protocol):
    def __call__(
        self, history: Sequence[dict[str, np.ndarray]], rng: torch.Generator
    ) -> np.ndarray: ...


@dataclass
class EpisodeRecord:
    """Per-episode outcome; ``trace`` holds ``(step, coverage)`` pairs."""

    seed: int | None
    init_state: list[float] | None
    success: bool
    max_coverage: float
    max_reward: float
    final_coverage: float
    success_step: int | None
    n_steps: int
    trace: list[tuple[int, float]]

    def to_dict(self) -> dict:
        return asdict(self)


def rollout_episode(
    env: PushTImageEnv,
    act: ActFn,
    obs_horizon: int,
    max_steps: int,
    success_threshold: float,
    rng: torch.Generator,
    seed: int | None = None,
    init_state: PushTState | np.ndarray | None = None,
    init_history: Sequence[dict[str, np.ndarray]] | None = None,
    on_frame: Callable[[np.ndarray], None] | None = None,
) -> EpisodeRecord:
    """Run one episode; exactly one of ``seed`` or ``(init_state, init_history)``."""
    if (seed is None) == (init_state is None):
        raise ValueError("Provide exactly one of seed or init_state")
    if seed is not None:
        obs, info = env.reset(seed=seed)
        history: deque = deque([obs] * obs_horizon, maxlen=obs_horizon)
        init_state_list = None
    else:
        if init_history is None or len(init_history) != obs_horizon:
            raise ValueError(f"init_history must hold {obs_horizon} observations")
        env.set_state_exact(init_state)
        history = deque(init_history, maxlen=obs_horizon)
        pose = init_state.pose if isinstance(init_state, PushTState) else init_state
        init_state_list = [float(v) for v in np.asarray(pose)]

    if on_frame is not None:
        on_frame(env.render().copy())
    step = 0
    max_coverage = 0.0
    max_reward = 0.0
    final_coverage = float(info["coverage"]) if seed is not None else 0.0
    success_step: int | None = None
    trace: list[tuple[int, float]] = []
    finished = False
    while step < max_steps and not finished:
        plan = act(list(history), rng)
        for action in plan:
            obs, reward, terminated, truncated, info = env.step(action)
            step += 1
            if on_frame is not None:
                on_frame(env.render().copy())
            history.append(obs)
            coverage = float(info["coverage"])
            trace.append((step, coverage))
            max_coverage = max(max_coverage, coverage)
            max_reward = max(max_reward, float(reward))
            final_coverage = coverage
            if coverage > success_threshold and success_step is None:
                success_step = step
            if terminated or truncated or step >= max_steps:
                finished = True
                break
    return EpisodeRecord(
        seed=seed,
        init_state=init_state_list,
        success=max_coverage > success_threshold,
        max_coverage=max_coverage,
        max_reward=max_reward,
        final_coverage=final_coverage,
        success_step=success_step,
        n_steps=step,
        trace=trace,
    )
