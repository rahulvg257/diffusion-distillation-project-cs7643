"""Receding-horizon rollout of one episode with the simulator paused during
inference (Alg. 8). Accepts either an episode seed or an externally supplied
initial state plus observation history (the entry point for Alg. 9).

Final stage: :func:`rollout_with_latency` is ``RolloutL`` (final Alg. 7), in
which ``L`` control steps of physics elapse during every planning call while the
previous command is held. ``L = 0`` is the paused rollout above (M-Alg. 7).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Callable, Protocol, Sequence

import numpy as np
import torch

from diff_dist.config import STALE_REPLAY, STALE_RULES, STALE_SKIP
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


class PlanFn(Protocol):
    """``PolicyPlan``: observation history -> full ``(T_p, 2)`` plan in env units."""

    def __call__(
        self, history: Sequence[dict[str, np.ndarray]], rng: torch.Generator
    ) -> np.ndarray: ...


@dataclass
class LatencyEpisodeRecord(EpisodeRecord):
    """Record of M-Alg. 7 plus the planning-call counts of final Alg. 7.

    ``latency_steps`` is ``L``; ``n_network_evaluations`` is
    ``n_planning_calls`` times the sampler's evaluations per call.
    """

    latency_steps: int
    stale_rule: str
    n_planning_calls: int
    n_network_evaluations: int


@dataclass
class LatencyRollout:
    """Result of :func:`rollout_with_latency`.

    Besides the episode record it exposes the state the loop ended in: the
    observation history (oldest first) and the last command sent to the
    environment (``None`` if no command was sent), which final Alg. 9 stores.
    """

    record: LatencyEpisodeRecord
    history: list[dict[str, np.ndarray]]
    last_command: np.ndarray | None


def executed_slice_start(obs_horizon: int, latency_steps: int, stale_rule: str) -> int:
    """Index ``q`` of the first executed plan entry (final Alg. 7, line 8).

    Entry ``j`` of a plan made at observation time ``k`` is the command for step
    ``k - (T_o - 1) + j``; after ``L`` elapsed steps the command for the present
    is entry ``T_o - 1 + L`` (rule ``skip``). Rule ``replay`` executes the
    original slice late.
    """
    if stale_rule == STALE_SKIP:
        return obs_horizon - 1 + latency_steps
    if stale_rule == STALE_REPLAY:
        return obs_horizon - 1
    raise ValueError(f"stale_rule must be one of {STALE_RULES}, got '{stale_rule}'")


def rollout_with_latency(
    env: PushTImageEnv,
    plan: PlanFn,
    history: Sequence[dict[str, np.ndarray]],
    obs_horizon: int,
    pred_horizon: int,
    action_horizon: int,
    max_steps: int,
    success_threshold: float,
    rng: torch.Generator,
    latency_steps: int = 0,
    stale_rule: str = STALE_SKIP,
    hold_action: np.ndarray | None = None,
    nfe_per_plan: int = 0,
    seed: int | None = None,
    init_state: PushTState | None = None,
    initial_coverage: float = 0.0,
    on_frame: Callable[[np.ndarray], None] | None = None,
) -> LatencyRollout:
    """``RolloutL`` (final Alg. 7): receding-horizon control with inference latency.

    The environment must already be at its start state and ``history`` hold the
    ``T_o`` observations available now. Per planning cycle: one plan is computed
    from the current history; physics advances ``latency_steps`` control steps
    with the previous command ``hold_action`` held (zero-order hold of the last
    target position sent, in env units); then ``T_a`` plan entries starting at
    :func:`executed_slice_start` are executed. The episode stops as soon as the
    environment terminates or ``max_steps`` control steps have elapsed, also in
    the middle of a hold, and no further command is sent.

    ``seed`` / ``init_state`` only label the record; ``initial_coverage`` is the
    record's final coverage if no step is taken. ``nfe_per_plan`` is the number
    of network evaluations of one planning call.

    Raises ``ValueError`` (a configuration error, never a silent truncation) if
    rule ``skip`` would read past the plan: ``T_o - 1 + L + T_a <= T_p`` is
    required, i.e. ``L <= 7`` at the default horizons.
    """
    if len(history) != obs_horizon:
        raise ValueError(f"history must hold {obs_horizon} observations")
    if latency_steps < 0:
        raise ValueError(f"latency_steps must be >= 0, got {latency_steps}")
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    slice_start = executed_slice_start(obs_horizon, latency_steps, stale_rule)
    if slice_start + action_horizon > pred_horizon:
        raise ValueError(
            f"Latency L={latency_steps} with stale rule '{stale_rule}' needs plan "
            f"entries up to {slice_start + action_horizon} but the plan has "
            f"T_p={pred_horizon}; require T_o - 1 + L + T_a <= T_p"
        )
    if latency_steps > 0 and hold_action is None:
        raise ValueError("latency_steps > 0 needs the previous command hold_action")

    window: deque = deque(history, maxlen=obs_horizon)
    held = None if hold_action is None else np.asarray(hold_action, dtype=np.float64)
    step = 0
    max_coverage = 0.0
    max_reward = 0.0
    final_coverage = initial_coverage
    success_step: int | None = None
    trace: list[tuple[int, float]] = []
    n_planning_calls = 0
    last_command: np.ndarray | None = None
    stopped = False

    def advance(action: np.ndarray) -> None:
        """``Advance`` of final Alg. 7, line 2: one control step and bookkeeping."""
        nonlocal step, max_coverage, max_reward, final_coverage, success_step
        nonlocal last_command, stopped
        obs, reward, terminated, truncated, info = env.step(action)
        step += 1
        last_command = action
        if on_frame is not None:
            on_frame(env.render().copy())
        window.append(obs)
        coverage = float(info["coverage"])
        trace.append((step, coverage))
        max_coverage = max(max_coverage, coverage)
        max_reward = max(max_reward, float(reward))
        final_coverage = coverage
        if coverage > success_threshold and success_step is None:
            success_step = step
        if terminated or truncated or step >= max_steps:
            stopped = True

    if on_frame is not None:
        on_frame(env.render().copy())
    while not stopped:
        full_plan = np.asarray(plan(list(window), rng))
        n_planning_calls += 1
        if full_plan.shape != (pred_horizon, 2):
            raise ValueError(
                f"PolicyPlan must return shape ({pred_horizon}, 2), "
                f"got {full_plan.shape}"
            )
        for _ in range(latency_steps):
            advance(held)
            if stopped:
                break
        if stopped:
            break
        for action in full_plan[slice_start : slice_start + action_horizon]:
            advance(action)
            held = action
            if stopped:
                break

    record = LatencyEpisodeRecord(
        seed=seed,
        init_state=(
            None if init_state is None else [float(v) for v in init_state.pose]
        ),
        success=max_coverage > success_threshold,
        max_coverage=max_coverage,
        max_reward=max_reward,
        final_coverage=final_coverage,
        success_step=success_step,
        n_steps=step,
        trace=trace,
        latency_steps=latency_steps,
        stale_rule=stale_rule,
        n_planning_calls=n_planning_calls,
        n_network_evaluations=n_planning_calls * nfe_per_plan,
    )
    return LatencyRollout(
        record=record, history=list(window), last_command=last_command
    )
