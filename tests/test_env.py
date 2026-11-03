"""Vendored Push-T env: seeding, state access and the Gymnasium contract."""

import numpy as np
import pytest

from diff_dist.envs.pusht import PushTImageEnv, PushTState, initial_state_for_seed

TWO_PI = 2 * np.pi


def expected_dp_draw(seed: int) -> np.ndarray:
    rs = np.random.RandomState(seed=seed)
    return np.array(
        [
            rs.randint(50, 450),
            rs.randint(50, 450),
            rs.randint(100, 400),
            rs.randint(100, 400),
            rs.randn() * 2 * np.pi - np.pi,
        ]
    )


@pytest.mark.parametrize("seed", [0, 100000, 100049, 200000])
def test_initial_state_matches_dp_random_state_draws(seed):
    assert np.array_equal(initial_state_for_seed(seed), expected_dp_draw(seed))


# Post-reset poses (agent_x, agent_y, block_x, block_y, block_angle) generated from
# the vendored env at upstream commit 5ba07ac6661db573af695b419a7947ecb704690f with
# legacy=True (pymunk 6.11.1). The legacy position-then-angle assignment shifts the
# block origin away from the drawn (335, 128) / (225, 338), so a legacy=False
# mutation fails this test.
LEGACY_RESET_POSES = {
    100000: [235.0, 124.0, 299.61288530901334, 145.20158073114663, -0.9049274284249247],
    200000: [51.0, 296.0, 230.0202685283092, 338.2809111910398, -6.171391063268912],
}


@pytest.mark.parametrize("seed", sorted(LEGACY_RESET_POSES))
def test_reset_applies_the_seeded_draw_with_legacy_order(seed):
    env = PushTImageEnv(legacy=True)
    obs, info = env.reset(seed=seed)
    draw = expected_dp_draw(seed)
    state = env.get_state()
    expected = np.array(LEGACY_RESET_POSES[seed])
    assert np.allclose(state.pose, expected, rtol=0, atol=1e-9)
    assert np.array_equal(state.pose[:2], draw[:2])
    assert np.array_equal(obs["agent_pos"], draw[:2])
    assert state.pose[4] == pytest.approx(draw[4])
    assert "coverage" in info and 0.0 <= info["coverage"] <= 1.0
    assert obs["image"].shape == (3, 96, 96) and obs["image"].dtype == np.float32
    assert 0.0 <= obs["image"].min() and obs["image"].max() <= 1.0
    env.close()


def test_reset_without_seed_fails_loudly():
    env = PushTImageEnv(legacy=True)
    with pytest.raises(ValueError):
        env.reset()


def test_step_signature_coverage_and_termination_rule():
    env = PushTImageEnv(legacy=True)
    env.reset(seed=7)
    obs, reward, terminated, truncated, info = env.step(np.array([256.0, 256.0]))
    assert set(obs) == {"image", "agent_pos"}
    assert truncated is False
    assert terminated == (info["coverage"] > env.success_threshold)
    assert reward == pytest.approx(np.clip(info["coverage"] / 0.95, 0, 1))
    env.close()


def test_set_state_exact_round_trip_zeroes_velocities():
    env = PushTImageEnv(legacy=True)
    env.reset(seed=3)
    for _ in range(20):
        env.step(env.get_state().pose[2:4] + np.array([5.0, 0.0]))
    moving = env.get_state()
    assert np.linalg.norm(moving.agent_velocity) > 0
    obs, info = env.set_state_exact(moving)
    restored = env.get_state()
    assert np.allclose(restored.pose, moving.pose, rtol=0, atol=1e-9)
    assert np.array_equal(restored.agent_velocity, np.zeros(2))
    assert np.array_equal(restored.block_velocity, np.zeros(2))
    assert restored.block_angular_velocity == 0.0
    assert "coverage" in info
    assert np.array_equal(obs["agent_pos"], moving.pose[:2])
    pose_only = np.array([100.0, 120.0, 300.0, 310.0, 0.7])
    env.set_state_exact(pose_only)
    assert np.allclose(env.get_state().pose, pose_only, rtol=0, atol=1e-9)
    assert isinstance(env.get_state(), PushTState)
    env.close()


def test_set_state_exact_works_before_any_reset():
    env = PushTImageEnv(legacy=True)
    obs, info = env.set_state_exact(np.array([200.0, 200.0, 256.0, 256.0, np.pi / 4]))
    assert info["coverage"] > 0.95
    assert obs["image"].shape == (3, 96, 96)
    env.close()
