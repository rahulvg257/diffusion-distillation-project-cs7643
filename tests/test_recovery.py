"""Snapshots, perturbation, paired trials and the action gap (final Algs. 9-12)."""

import json

import numpy as np
import pytest
import torch

import diff_dist.recovery as recovery
from diff_dist.config import RecoveryConfig
from diff_dist.envs.pusht import PushTImageEnv, PushTState
from diff_dist.evaluate import evaluate_policy, write_eval_json
from diff_dist.policy import build_arm_policy
from diff_dist.recovery import (
    COVERAGE_ATOL,
    ArmRunner,
    Snapshot,
    action_gap,
    collect_snapshots,
    compare_with_reference_eval,
    executed_gap,
    load_snapshots,
    perturb,
    perturbation_grid,
    perturbed_state,
    run_recovery_study,
    save_snapshots,
    trial_seed,
)
from diff_dist.rollout import rollout_episode

from test_ctm import tiny_config, tiny_teacher, warm_started_student
from test_policy_rollout import env_normalizers

THRESHOLD = 0.95
AGENT_RADIUS = 15.0
# With the block at angle 0 and origin (300, 300) its horizontal bar spans
# x in [240, 360], y in [300, 330]; the stem spans x in [285, 315], y in [330, 420].
BLOCK_ORIGIN = (300.0, 300.0)
DYADIC_SLOP = 0.125  # exactly representable, so "exactly at the tolerance" is exact


def make_state(agent, block=BLOCK_ORIGIN, angle=0.0, moving=True) -> PushTState:
    return PushTState(
        pose=np.array([agent[0], agent[1], block[0], block[1], angle]),
        agent_velocity=np.array([3.0, -2.0]) if moving else np.zeros(2),
        block_velocity=np.array([1.5, 0.5]) if moving else np.zeros(2),
        block_angular_velocity=0.25 if moving else 0.0,
    )


def make_snapshot(env: PushTImageEnv, state: PushTState, seed: int = 0) -> Snapshot:
    env.rebuild_space()
    obs, info = env.set_state_full(state)
    previous = {"image": obs["image"] * 0.5, "agent_pos": obs["agent_pos"] - 1.0}
    return Snapshot(
        seed=seed,
        step=50,
        state=state,
        obs_prev=previous,
        obs_curr=obs,
        last_action=np.array([state.pose[0] + 4.0, state.pose[1] - 4.0]),
        coverage_pre=float(info["coverage"]),
    )


@pytest.fixture
def env():
    environment = PushTImageEnv(legacy=True)
    yield environment
    environment.close()


# ----- state restore -----------------------------------------------------------------
def test_set_state_full_restores_poses_and_velocities_without_stepping(env):
    env.reset(seed=3)
    for _ in range(25):
        env.step(env.get_state().pose[2:4] + np.array([5.0, 0.0]))
    moving = env.get_state()
    assert np.linalg.norm(moving.agent_velocity) > 0
    assert np.linalg.norm(moving.block_velocity) > 0
    assert moving.block_angular_velocity != 0.0
    env.rebuild_space()
    assert not np.allclose(env.get_state().pose, moving.pose)  # construction poses
    obs, info = env.set_state_full(moving)
    restored = env.get_state()
    assert np.allclose(restored.pose, moving.pose, rtol=0, atol=1e-9)
    assert np.array_equal(restored.agent_velocity, moving.agent_velocity)
    assert np.array_equal(restored.block_velocity, moving.block_velocity)
    assert restored.block_angular_velocity == moving.block_angular_velocity
    assert np.array_equal(obs["agent_pos"], moving.pose[:2])
    assert obs["image"].shape == (3, 96, 96) and "coverage" in info
    assert info["coverage"] == pytest.approx(env.coverage_of_state(moving), abs=1e-12)
    with pytest.raises(TypeError):
        env.set_state_full(moving.pose)


def test_restored_state_continues_exactly_when_nothing_is_in_contact(env):
    start = make_state(agent=(100.0, 100.0), block=(350.0, 350.0))
    command = np.array([130.0, 90.0])
    env.rebuild_space()
    env.set_state_full(start)
    env.step(command)
    expected = env.get_state()
    env.rebuild_space()
    env.set_state_full(start)
    env.step(command)
    repeated = env.get_state()
    assert np.array_equal(repeated.pose, expected.pose)
    assert np.array_equal(repeated.block_velocity, expected.block_velocity)
    # The stored velocities matter: zeroing them changes the next state.
    env.rebuild_space()
    env.set_state_exact(start)
    env.step(command)
    assert not np.allclose(env.get_state().pose, expected.pose)


# ----- snapshots ---------------------------------------------------------------------
def reference_policy():
    return build_arm_policy(
        "T-H18", tiny_teacher(), env_normalizers(), tiny_config(), "cpu"
    )


def test_snapshots_reproduce_the_stored_reference_rollouts(tmp_path):
    policy = reference_policy()
    cfg = tiny_config()
    cfg.eval.max_steps = 28
    cfg.eval.bootstrap_samples = 10
    seeds = [100000, 100001]
    snapshot_step = 20
    # The stored evaluation (M-Alg. 8) on this machine and build ...
    records, summary = evaluate_policy(policy.act, seeds, cfg, "cpu")
    eval_path = write_eval_json(tmp_path, cfg, None, {}, {}, records, summary)
    # ... and the re-run reference rollouts stopped at the snapshot step.
    snapshots, report = collect_snapshots(
        policy, seeds, snapshot_step, THRESHOLD, "cpu"
    )
    assert [z.seed for z in snapshots] == seeds and report["finished_early"] == []
    for record, reference in zip(records, report["references"]):
        stored = [coverage for _, coverage in record.trace]
        # Equal up to the summation order of the coverage area (COVERAGE_ATOL).
        assert reference["coverage_trace"] == pytest.approx(
            stored[:snapshot_step], rel=0, abs=COVERAGE_ATOL
        )
        assert len(reference["coverage_trace"]) == snapshot_step
    assert compare_with_reference_eval(report["references"], eval_path) == []

    # Each snapshot is the simulator state after exactly snapshot_step steps.
    env = PushTImageEnv(legacy=True)
    commands: list[np.ndarray] = []
    original_step = env.step

    def recording_step(action):
        commands.append(np.array(action))
        return original_step(action)

    env.step = recording_step
    record = rollout_episode(
        env,
        policy.act,
        2,
        snapshot_step,
        THRESHOLD,
        torch.Generator().manual_seed(seeds[0]),
        seed=seeds[0],
    )
    z = snapshots[0]
    state = env.get_state()
    assert np.array_equal(z.state.pose, state.pose)
    assert np.array_equal(z.state.agent_velocity, state.agent_velocity)
    assert np.array_equal(z.state.block_velocity, state.block_velocity)
    assert z.state.block_angular_velocity == state.block_angular_velocity
    assert z.step == snapshot_step == len(commands)
    assert np.array_equal(z.last_action, commands[-1])
    assert z.coverage_pre == pytest.approx(record.final_coverage, abs=COVERAGE_ATOL)
    assert np.array_equal(z.obs_curr["agent_pos"], state.pose[:2])
    assert not np.array_equal(z.obs_prev["agent_pos"], z.obs_curr["agent_pos"])
    env.close()
    # The terminal sampler step (sigma_min -> 0) is measured in pixels.
    terminal = report["terminal_step_pixels"]
    assert terminal["n_planning_calls"] == 2 * 3  # steps 0, 8, 16 for each seed
    assert 0.0 <= terminal["mean"] <= terminal["max"]

    # A stored trace that differs is reported.
    payload = json.loads(eval_path.read_text())
    payload["episodes"][1]["trace"][5][1] += 1e-9  # far above COVERAGE_ATOL
    eval_path.write_text(json.dumps(payload))
    assert compare_with_reference_eval(report["references"], eval_path) == [seeds[1]]


def test_finished_rollouts_are_skipped_and_snapshots_round_trip(tmp_path):
    policy = reference_policy()
    # With a threshold below any coverage every rollout counts as finished early.
    snapshots, report = collect_snapshots(policy, [100000], 4, -1.0, "cpu")
    assert snapshots == [] and report["finished_early"] == [100000]
    assert report["references"][0]["finished_early"]
    with pytest.raises(ValueError):
        save_snapshots(tmp_path / "empty", snapshots, {})

    snapshots, report = collect_snapshots(policy, [100000, 100002], 9, THRESHOLD, "cpu")
    save_snapshots(
        tmp_path / "snap", snapshots, {"teacher_checkpoint": {"sha256": "x"}}
    )
    loaded, meta = load_snapshots(tmp_path / "snap")
    assert meta["teacher_checkpoint"] == {"sha256": "x"} and "arrays_sha256" in meta
    assert len(loaded) == 2
    for original, copy in zip(snapshots, loaded):
        assert (copy.seed, copy.step) == (original.seed, original.step)
        assert np.array_equal(copy.state.pose, original.state.pose)
        assert np.array_equal(copy.state.agent_velocity, original.state.agent_velocity)
        assert np.array_equal(copy.state.block_velocity, original.state.block_velocity)
        assert (
            copy.state.block_angular_velocity == original.state.block_angular_velocity
        )
        for a, b in zip(copy.history, original.history):
            assert np.array_equal(a["image"], b["image"])
            assert a["image"].dtype == np.float32
            assert np.array_equal(a["agent_pos"], b["agent_pos"])
        assert np.array_equal(copy.last_action, original.last_action)
        assert copy.coverage_pre == original.coverage_pre
    arrays = tmp_path / "snap" / "snapshots.npz"
    arrays.write_bytes(arrays.read_bytes() + b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        load_snapshots(tmp_path / "snap")


# ----- perturbation ------------------------------------------------------------------
@pytest.mark.parametrize(
    "direction, shift", [(0, (1, 0)), (1, (0, 1)), (2, (-1, 0)), (3, (0, -1))]
)
def test_perturb_moves_only_the_block_by_exactly_delta(env, direction, shift):
    snapshot = make_snapshot(env, make_state(agent=(100.0, 100.0)))
    delta = 20.0
    result = perturb(env, snapshot, delta, direction, THRESHOLD)
    before, after = snapshot.state, result.state
    assert after.pose[2] - before.pose[2] == delta * shift[0]
    assert after.pose[3] - before.pose[3] == delta * shift[1]
    assert np.array_equal(after.pose[[0, 1, 4]], before.pose[[0, 1, 4]])
    assert np.array_equal(after.agent_velocity, before.agent_velocity)
    assert np.array_equal(after.block_velocity, before.block_velocity)
    assert after.block_angular_velocity == before.block_angular_velocity
    assert result.valid and result.failed_conditions == []
    # The environment now holds the perturbed state, velocities included.
    current = env.get_state()
    assert np.allclose(current.pose, after.pose, rtol=0, atol=1e-9)
    assert np.array_equal(current.block_velocity, before.block_velocity)
    # History: the snapshot's pre-bump frame, then the re-rendered post-bump frame.
    assert np.array_equal(result.history[0]["image"], snapshot.obs_prev["image"])
    assert result.history[0] is not snapshot.obs_prev
    assert np.array_equal(result.history[1]["agent_pos"], before.pose[:2])
    assert not np.array_equal(result.history[1]["image"], snapshot.obs_curr["image"])
    assert result.coverage_post == pytest.approx(env._coverage(), abs=1e-12)


def test_rotation_is_applied_to_the_block_angle_only(env):
    state = make_state(agent=(100.0, 100.0))
    rotated = perturbed_state(state, 0.0, 0, 0.3)
    assert rotated.pose[4] == 0.3 and np.array_equal(rotated.pose[:4], state.pose[:4])
    with pytest.raises(ValueError):
        perturbed_state(state, 1.0, 4, 0.0)
    with pytest.raises(ValueError):
        perturbed_state(state, -1.0, 0, 0.0)


def test_zero_displacement_is_valid_even_in_deep_contact(env):
    # Agent centre inside the horizontal bar, 10 units above its lower edge.
    inside = make_state(agent=(300.0, 310.0))
    snapshot = make_snapshot(env, inside)
    result = perturb(env, snapshot, 0.0, 0, THRESHOLD)
    assert result.valid and result.failed_conditions == []
    # Signed distance -10 inside the polygon: penetration = radius + 10 > radius.
    assert result.penetration_before == result.penetration_after == AGENT_RADIUS + 10.0
    assert np.array_equal(result.state.pose, inside.pose)
    assert np.array_equal(result.history[1]["image"], snapshot.obs_curr["image"])


@pytest.mark.parametrize(
    "delta, valid",
    [
        (DYADIC_SLOP / 2, True),  # below the tolerance
        (DYADIC_SLOP, True),  # exactly at the tolerance
        (DYADIC_SLOP + 2.0**-10, False),  # above it
        (5.0, False),
    ],
)
def test_added_penetration_is_bounded_by_the_collision_slop(env, delta, valid):
    # Agent disc touching the bar's lower edge from below: distance 15, penetration 0.
    touching = make_state(agent=(300.0, 285.0))
    snapshot = make_snapshot(env, touching)
    env.space.collision_slop = DYADIC_SLOP  # the tolerance is read from the space
    result = perturb(env, snapshot, delta, 3, THRESHOLD)  # block moves down by delta
    assert result.collision_slop == DYADIC_SLOP
    assert result.penetration_before == 0.0
    assert result.penetration_after == delta
    assert result.valid == valid
    assert result.failed_conditions == ([] if valid else ["penetration"])


def test_tolerance_defaults_to_the_slop_of_the_space(env):
    touching = make_state(agent=(300.0, 285.0))
    snapshot = make_snapshot(env, touching)
    slop = env.collision_slop
    assert slop == pytest.approx(0.1) and slop == env.space.collision_slop
    assert perturb(env, snapshot, 0.05, 3, THRESHOLD).valid
    assert not perturb(env, snapshot, 0.2, 3, THRESHOLD).valid


def test_existing_overlap_is_preserved_and_moving_away_is_accepted(env):
    # Agent 3 units into the bar from below (distance 12 to the lower edge).
    overlapping = make_state(agent=(300.0, 288.0))
    snapshot = make_snapshot(env, overlapping)
    assert env.penetration_depth(overlapping) == 3.0
    away = perturb(env, snapshot, 10.0, 1, THRESHOLD)  # block moves up, away
    assert away.valid and away.penetration_before == 3.0
    assert away.penetration_after == 0.0
    sideways = perturb(env, snapshot, 10.0, 0, THRESHOLD)  # slides along the edge
    assert sideways.valid and sideways.penetration_after == 3.0
    deeper = perturb(env, snapshot, 10.0, 3, THRESHOLD)  # block moves onto the agent
    assert not deeper.valid and deeper.failed_conditions == ["penetration"]
    assert deeper.penetration_after == 13.0


def test_agent_centre_inside_a_polygon_exceeds_the_agent_radius(env):
    assert env.agent_radius == AGENT_RADIUS
    centre_of_stem = make_state(agent=(300.0, 375.0))
    # 15 units from the nearest stem edge, inside: signed distance -15.
    assert env.penetration_depth(centre_of_stem) == 2 * AGENT_RADIUS
    assert env.penetration_depth(make_state(agent=(300.0, 250.0))) == 0.0
    # A rotated block: the query follows the pose of the state, not of the env.
    rotated = make_state(agent=(300.0, 375.0), angle=np.pi)
    assert env.penetration_depth(rotated) == 0.0


def test_displacement_out_of_the_walls_is_rejected_with_its_reason(env):
    low, high = env.wall_interior()
    assert (low, high) == (7.0, 504.0)
    # Bar spans x in [380, 500]: 10 units to the right crosses the wall face at 504.
    near_wall = make_state(agent=(100.0, 100.0), block=(440.0, 300.0))
    snapshot = make_snapshot(env, near_wall)
    assert env.block_inside_walls(near_wall)
    outside = perturb(env, snapshot, 10.0, 0, THRESHOLD)
    assert not outside.valid and outside.failed_conditions == ["outside_walls"]
    assert perturb(env, snapshot, 10.0, 2, THRESHOLD).valid
    assert perturb(env, snapshot, 0.0, 0, THRESHOLD).valid


def test_displacement_onto_the_goal_is_rejected_with_its_reason(env):
    goal_x, goal_y, goal_angle = 256.0, 256.0, np.pi / 4
    beside_goal = make_state(
        agent=(60.0, 60.0), block=(goal_x - 10.0, goal_y), angle=goal_angle
    )
    snapshot = make_snapshot(env, beside_goal)
    assert snapshot.coverage_pre < THRESHOLD
    onto_goal = perturb(env, snapshot, 10.0, 0, THRESHOLD)
    assert onto_goal.coverage_post > THRESHOLD
    assert not onto_goal.valid and onto_goal.failed_conditions == ["covers_goal"]
    assert perturb(env, snapshot, 10.0, 2, THRESHOLD).valid


def test_perturbation_grid_has_one_plus_four_per_positive_level():
    grid = perturbation_grid((0.0, 10.0, 20.0, 40.0))
    assert len(grid) == 1 + 3 * 4
    assert grid[0] == (0, 0.0, 0)
    assert [g for g in grid if g[0] == 2] == [(2, 20.0, k) for k in range(4)]


# ----- paired trials -----------------------------------------------------------------
STUDY_LEVELS = (0.0, 10.0)
STUDY_MAX_STEPS = 12
T_P = 16


def noisy_plan(scale: float):
    """Scripted planner: targets around the agent, perturbed by the trial's noise."""

    def plan(history, rng):
        noise = torch.randn((T_P, 2), generator=rng).numpy().astype(np.float64)
        return history[-1]["agent_pos"][None, :] + scale * noise

    return plan


def study_snapshots(env) -> list[Snapshot]:
    return [
        make_snapshot(env, make_state(agent=(300.0, 286.0)), seed=100000),
        make_snapshot(
            env, make_state(agent=(120.0, 400.0), block=(250.0, 200.0)), seed=100001
        ),
    ]


def study_config() -> RecoveryConfig:
    return RecoveryConfig(levels=STUDY_LEVELS, max_steps=STUDY_MAX_STEPS, study_seed=5)


def runners(order: str) -> list[ArmRunner]:
    arms = {
        "A": ArmRunner("A", noisy_plan(30.0), 35, ("paused", "live"), 2, 42),
        "B": ArmRunner("B", noisy_plan(5.0), 1, ("paused", "live"), 1, 42),
    }
    return [arms[name] for name in order]


def run_study(env, order: str = "AB"):
    data_cfg = tiny_config().data
    return run_recovery_study(
        study_snapshots(env),
        runners(order),
        study_config(),
        data_cfg,
        THRESHOLD,
        "skip",
        "cpu",
        make_env=lambda: env,
    )


def test_every_arm_starts_a_trial_from_the_same_state_noise_and_command(
    env, monkeypatch
):
    starts: list[dict] = []
    original = recovery.rollout_with_latency

    def capture(env_, plan, history, *args, **kwargs):
        state = env_.get_state()
        starts.append(
            {
                "pose": state.pose.copy(),
                "velocity": np.concatenate(
                    [
                        state.agent_velocity,
                        state.block_velocity,
                        [state.block_angular_velocity],
                    ]
                ),
                "history": [
                    (o["image"].copy(), o["agent_pos"].copy()) for o in history
                ],
                "hold": kwargs["hold_action"].copy(),
                "rng": kwargs["rng"].get_state().clone(),
                "latency": kwargs["latency_steps"],
            }
        )
        return original(env_, plan, history, *args, **kwargs)

    monkeypatch.setattr(recovery, "rollout_with_latency", capture)
    monkeypatch.setattr(env, "close", lambda: None)
    result = run_study(env)
    valid = [p for p in result["perturbations"] if p["valid"]]
    per_trial = 4  # two arms, each paused and live
    assert len(result["trials"]) == len(starts) == per_trial * len(valid)
    assert len(valid) >= 6
    for i in range(0, len(starts), per_trial):
        group = starts[i : i + per_trial]
        assert [g["latency"] for g in group] == [0, 2, 0, 1]
        first = group[0]
        for other in group[1:]:
            assert np.array_equal(other["pose"], first["pose"])
            assert np.array_equal(other["velocity"], first["velocity"])
            assert np.array_equal(other["hold"], first["hold"])
            assert torch.equal(other["rng"], first["rng"])
            for (img_a, pos_a), (img_b, pos_b) in zip(
                other["history"], first["history"]
            ):
                assert np.array_equal(img_a, img_b) and np.array_equal(pos_a, pos_b)
    # Different trials use different generator states.
    assert not torch.equal(starts[0]["rng"], starts[per_trial]["rng"])
    # The held command is the snapshot's last command; the seed is SeedSequence-based.
    snapshot = study_snapshots(env)[0]
    assert np.array_equal(starts[0]["hold"], snapshot.last_action)
    expected = torch.Generator().manual_seed(trial_seed(5, 100000, 0, 0))
    assert torch.equal(starts[0]["rng"], expected.get_state())
    assert trial_seed(5, 100000, 0, 0) == int(
        np.random.SeedSequence([5, 100000, 0, 0]).generate_state(1, dtype=np.uint64)[0]
    )
    assert trial_seed(5, 100000, 1, 0) != trial_seed(5, 100000, 0, 1)


def test_trial_records_do_not_depend_on_the_order_of_the_arms(env, monkeypatch):
    monkeypatch.setattr(env, "close", lambda: None)
    forward = run_study(env, "AB")
    backward = run_study(env, "BA")

    def keyed(result):
        return {
            (t["arm"], t["timing"], t["seed"], t["level_index"], t["direction"]): t
            for t in result["trials"]
        }

    assert forward["perturbations"] == backward["perturbations"]
    trials, reordered = keyed(forward), keyed(backward)
    assert set(trials) == set(reordered)
    coverage_fields = ("cov_max", "cov_final", "trace")
    for key, trial in trials.items():
        other = reordered[key]
        for field in trial:
            if field in coverage_fields:
                # Coverage carries the summation-order rounding of COVERAGE_ATOL.
                assert other[field] == pytest.approx(
                    trial[field], rel=0, abs=COVERAGE_ATOL
                ), (key, field)
            else:
                assert other[field] == trial[field], (key, field)
    assert len(trials) == len(forward["trials"])
    trial = trials[("A", "live", 100000, 0, 0)]
    assert trial["latency_steps"] == 2 and trial["train_seed"] == 42
    assert trial["n_steps"] == len(trial["trace"]) == STUDY_MAX_STEPS
    # 12 steps with L = 2: cycles of 10 steps, so two planning calls of 35 NFE.
    assert trial["n_planning_calls"] == 2 and trial["n_network_evaluations"] == 70
    assert trial["success"] is False and trial["censored"]
    assert trial["t_rec"] == STUDY_MAX_STEPS
    assert trial["cov_max"] == max(trial["trace"])
    assert trial["cov_final"] == trial["trace"][-1]
    # Arms differ, so the paired design is not vacuous.
    assert (
        trials[("A", "paused", 100000, 0, 0)]["trace"]
        != trials[("B", "paused", 100000, 0, 0)]["trace"]
    )


def test_invalid_perturbations_are_dropped_for_every_arm(env, monkeypatch):
    monkeypatch.setattr(env, "close", lambda: None)
    result = run_study(env)
    invalid = [p for p in result["perturbations"] if not p["valid"]]
    # The first snapshot has the agent 1 unit into the bar from below; moving the
    # block down by 10 deepens the overlap and is the only excluded perturbation.
    assert [(p["seed"], p["delta"], p["direction"]) for p in invalid] == [
        (100000, 10.0, 3)
    ]
    assert invalid[0]["failed_conditions"] == ["penetration"]
    assert invalid[0]["penetration_before"] == 1.0
    assert invalid[0]["penetration_after"] == 11.0
    keys = {(t["seed"], t["level_index"], t["direction"]) for t in result["trials"]}
    assert (100000, 1, 3) not in keys and (100000, 0, 0) in keys
    assert len(result["perturbations"]) == 2 * 5
    with pytest.raises(ValueError, match="no measured latency"):
        run_recovery_study(
            study_snapshots(env)[:1],
            [ArmRunner("C", noisy_plan(1.0), 1, ("live",))],
            study_config(),
            tiny_config().data,
            THRESHOLD,
            "skip",
            "cpu",
            make_env=lambda: env,
        )


# ----- action gap --------------------------------------------------------------------
def test_executed_gap_is_the_rms_distance_over_the_executed_entries():
    plan_a = np.zeros((16, 2))
    plan_b = np.zeros((16, 2))
    plan_b[1:9] = [3.0, 4.0]  # executed entries 1..8 differ by a 3-4-5 triangle
    plan_b[0] = plan_b[9] = [100.0, 100.0]  # not executed: ignored
    assert executed_gap(plan_a, plan_b, 1, 8) == pytest.approx(5.0)
    plan_b[1] = [0.0, 0.0]
    assert executed_gap(plan_a, plan_b, 1, 8) == pytest.approx(np.sqrt(7 * 25 / 8))


def gap_policies():
    teacher = tiny_teacher(output_gain=3.0)
    student = warm_started_student(teacher)
    cfg = tiny_config()
    return {
        arm: build_arm_policy(arm, teacher, env_normalizers(), cfg, "cpu", student)
        for arm in recovery.ACTION_GAP_ARMS
    }


def test_action_gap_pairs_noise_and_reports_three_gaps_in_pixels(env, monkeypatch):
    monkeypatch.setattr(env, "close", lambda: None)
    policies = gap_policies()
    cfg = RecoveryConfig(
        levels=STUDY_LEVELS,
        study_seed=5,
        action_gap_draws=2,
        action_gap_batch_histories=3,
    )
    snapshots = study_snapshots(env)
    result = action_gap(
        snapshots, policies, cfg, THRESHOLD, "cpu", make_env=lambda: env
    )
    valid = [p for p in result["perturbations"] if p["valid"]]
    gaps = result["gaps"]
    assert len(gaps) == 2 * len(valid)
    assert {g["draw"] for g in gaps} == {1, 2}  # j = 1..K (final Alg. 12)
    for gap in gaps:
        assert gap["gap_teacher_teacher"] > 0
        # The warm-started student is the Euler step of the teacher denoiser, so
        # with the same noise it stays within the warm-start bound of arm T-1:
        # per coordinate (sigma_min / sigma_max) |x_T - D| <= about
        # 2.5e-5 * 3.5 sigma_max = 0.007 normalized = 1.8 px on a 512 px axis,
        # hence at most sqrt(2) * 1.8 px = 2.5 px between the two gaps.
        assert gap["gap_student_teacher"] == pytest.approx(
            gap["gap_one_eval_teacher"], abs=3.0
        )

    # One record by hand: same seeds, same noise for the three arms, other noise
    # for the teacher's own spread.
    first = gaps[0]
    start = perturb(env, snapshots[0], 0.0, 0, THRESHOLD)
    assert first["draw"] == 1
    rng = torch.Generator().manual_seed(trial_seed(5, first["seed"], 0, 0, 1))
    z = torch.randn((T_P, 2), generator=rng)
    z_other = torch.randn((T_P, 2), generator=rng)
    teacher = policies["T-H18"]
    sigma_max = teacher.cfg.edm.sigma_max
    plan_teacher = teacher.plan_from_noise([start.history], sigma_max * z[None])[0]
    plan_student = policies["S-1"].plan_from_noise(
        [start.history], sigma_max * z[None]
    )[0]
    plan_other = teacher.plan_from_noise([start.history], sigma_max * z_other[None])[0]
    assert first["gap_student_teacher"] == pytest.approx(
        executed_gap(plan_student, plan_teacher, 1, 8), abs=1e-2
    )
    assert first["gap_teacher_teacher"] == pytest.approx(
        executed_gap(plan_other, plan_teacher, 1, 8), abs=1e-2
    )
    # Batching over histories does not change the result beyond rounding.
    cfg_single = RecoveryConfig(
        levels=STUDY_LEVELS,
        study_seed=5,
        action_gap_draws=2,
        action_gap_batch_histories=1,
    )
    single = action_gap(
        snapshots, policies, cfg_single, THRESHOLD, "cpu", make_env=lambda: env
    )
    for a, b in zip(gaps, single["gaps"]):
        assert (a["seed"], a["direction"], a["draw"]) == (
            b["seed"],
            b["direction"],
            b["draw"],
        )
        assert a["gap_student_teacher"] == pytest.approx(
            b["gap_student_teacher"], abs=1e-2
        )
    with pytest.raises(ValueError, match="needs the arms"):
        action_gap(snapshots, {"T-H18": teacher}, cfg, THRESHOLD, "cpu")


def test_action_gap_seeds_use_the_draw_index_one_to_k(env, monkeypatch):
    """Final Alg. 12, lines 1-2: j = 1..K enters the generator's seed tuple."""
    monkeypatch.setattr(env, "close", lambda: None)
    keys: list[tuple] = []
    real_trial_seed = recovery.trial_seed

    def recording_trial_seed(*key):
        keys.append(key)
        return real_trial_seed(*key)

    monkeypatch.setattr(recovery, "trial_seed", recording_trial_seed)
    cfg = RecoveryConfig(levels=(0.0,), study_seed=5, action_gap_draws=4)
    result = action_gap(
        study_snapshots(env)[:1],
        gap_policies(),
        cfg,
        THRESHOLD,
        "cpu",
        make_env=lambda: env,
    )
    assert keys == [(5, 100000, 0, 0, j) for j in (1, 2, 3, 4)]
    assert [g["draw"] for g in result["gaps"]] == [1, 2, 3, 4]
