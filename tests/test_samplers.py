"""Euler sampler (final Alg. 6), student sampling (final Alg. 5), the
PolicyPlan / PolicyAct split and the warm-start plan comparison (final Sec. 10)."""

import json

import numpy as np
import pytest
import torch

from diff_dist.config import ARM_SAMPLERS, EDMConfig
from diff_dist.models.edm import clipped, euler_sample, heun_sample, karras_sigmas
from diff_dist.policy import ACTION_DIM, Policy, build_arm_policy, network_evaluations
from diff_dist.warm_start_gate import GATE_FLOAT_TOLERANCE, compare_plans

from test_ctm import (
    T_P,
    exact_jump,
    gaussian_denoiser,
    tiny_config,
    tiny_teacher,
    warm_started_student,
)
from test_edm import out_of_range_denoiser
from test_policy_rollout import env_normalizers, fake_obs

EDM = EDMConfig()
EULER_STEP_COUNTS = (16, 32, 64, 128, 256)
T_A = 8
T_O = 2


def flat_gaussian_denoiser(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return gaussian_denoiser(x[:, :, None], sigma)[:, :, 0]


def test_euler_with_one_step_equals_heun_with_one_step():
    gen = torch.Generator().manual_seed(0)
    x_init = EDM.sigma_max * torch.randn(3, T_P, ACTION_DIM, generator=gen)
    sigmas = karras_sigmas(1, EDM)
    denoise = clipped(gaussian_denoiser)
    assert torch.equal(
        euler_sample(denoise, x_init, sigmas), heun_sample(denoise, x_init, sigmas)
    )


def test_euler_step_is_a_convex_combination_of_state_and_denoiser():
    gen = torch.Generator().manual_seed(1)
    x_init = EDM.sigma_max * torch.randn(2, T_P, ACTION_DIM, generator=gen).double()
    sigmas = karras_sigmas(4, EDM)
    trajectory = euler_sample(
        out_of_range_denoiser_3d, x_init, sigmas, return_trajectory=True
    )
    assert len(trajectory) == 5  # x_0 .. x_N: N network evaluations
    for i in range(4):
        r = (sigmas[i + 1] / sigmas[i]).item()
        denoised = out_of_range_denoiser_3d(trajectory[i], sigmas[i].expand(2))
        expected = r * trajectory[i] + (1.0 - r) * denoised
        assert torch.allclose(trajectory[i + 1], expected, rtol=1e-12, atol=1e-12)
    # The terminal step (r = 0) returns the denoiser output itself.
    last = out_of_range_denoiser_3d(trajectory[3], sigmas[3].expand(2))
    assert torch.allclose(trajectory[4], last, rtol=1e-12, atol=1e-12)


def out_of_range_denoiser_3d(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return out_of_range_denoiser(x.flatten(1), sigma).reshape(x.shape)


def test_euler_counts_one_evaluation_per_step():
    calls = []

    def counting(x, sigma):
        calls.append(sigma[0].item())
        return gaussian_denoiser(x, sigma)

    x_init = torch.ones(1, T_P, ACTION_DIM)
    euler_sample(counting, x_init, karras_sigmas(8, EDM))
    assert len(calls) == 8 == network_evaluations("euler", 8)
    calls.clear()
    heun_sample(counting, x_init, karras_sigmas(8, EDM))
    assert len(calls) == 15 == network_evaluations("heun", 8)
    assert network_evaluations("student", 1) == 1
    # NFE column of final Table 1.
    nfe = {arm: network_evaluations(*spec) for arm, spec in ARM_SAMPLERS.items()}
    assert nfe == {
        "T-H18": 35,
        "S-1": 1,
        "T-H8": 15,
        "T-H4": 7,
        "T-H2": 3,
        "T-1": 1,
        "T-E8": 8,
        "T-E4": 4,
        "T-E2": 2,
        "T-E18": 18,
    }


def test_euler_converges_at_first_order_on_the_gaussian():
    x_init = torch.ones(1, 1, dtype=torch.float64)
    errors = []
    for n in EULER_STEP_COUNTS:
        sigmas = karras_sigmas(n, EDM)
        trajectory = euler_sample(
            flat_gaussian_denoiser, x_init, sigmas, return_trajectory=True
        )
        exact = exact_jump(x_init[:, :, None], sigmas[0:1], sigmas[n - 1 : n]).item()
        errors.append(abs(trajectory[n - 1].item() - exact))
    ratios = [a / b for a, b in zip(errors, errors[1:])]
    # Doubling the step count halves the error (first order), from above.
    assert all(1.9 < ratio < 2.6 for ratio in ratios), ratios
    assert ratios[-1] == pytest.approx(2.0, abs=0.1)


def test_euler_output_stays_in_range_when_clipping_is_on():
    x_init = EDM.sigma_max * torch.randn(
        4, T_P * ACTION_DIM, generator=torch.Generator().manual_seed(2)
    )
    for n in (1, 2, 4, 8, 18):
        sigmas = karras_sigmas(n, EDM)
        out = euler_sample(clipped(out_of_range_denoiser), x_init, sigmas)
        unclipped = euler_sample(out_of_range_denoiser, x_init, sigmas)
        # x - (x - D) is D up to rounding at the magnitude of the previous state.
        rounding = 4 * torch.finfo(torch.float32).eps * EDM.sigma_max * 4
        assert out.abs().max().item() <= 1.0 + rounding
        if n <= 2:
            assert unclipped.abs().max().item() > 1.0


def make_policies(output_gain: float = 1.0):
    teacher = tiny_teacher(output_gain=output_gain)
    student = warm_started_student(teacher)
    cfg = tiny_config()
    arms = {
        arm: build_arm_policy(arm, teacher, env_normalizers(), cfg, "cpu", student)
        for arm in ARM_SAMPLERS
    }
    return arms, teacher, student


def test_arms_use_the_sampler_and_step_count_of_table_1():
    arms, _, _ = make_policies()
    for arm, (kind, steps) in ARM_SAMPLERS.items():
        policy = arms[arm]
        assert (policy.sampler_kind, policy.num_steps) == (kind, steps)
        assert policy.nfe == network_evaluations(kind, steps)
    assert arms["S-1"].student is not None and arms["T-H18"].student is None
    with pytest.raises(ValueError):
        Policy(
            arms["T-1"].net, env_normalizers(), tiny_config(), "cpu", sampler_kind="x"
        )
    with pytest.raises(ValueError, match="needs a StudentNet"):
        Policy(
            arms["T-1"].net,
            env_normalizers(),
            tiny_config(),
            "cpu",
            sampler_kind="student",
        )


def test_every_sampler_consumes_one_draw_and_shares_the_teacher_noise():
    arms, _, _ = make_policies()
    obs_rng = np.random.default_rng(0)
    history = [fake_obs(obs_rng), fake_obs(obs_rng)]
    reference = torch.Generator().manual_seed(17)
    expected_noise = torch.randn((1, T_P, ACTION_DIM), generator=reference)
    expected_state = reference.get_state()
    for arm, policy in arms.items():
        seen: list[torch.Tensor] = []
        original = policy.sample

        def spy(cond, x_init, return_trajectory=False, _original=original, _seen=seen):
            _seen.append(x_init.clone())
            return _original(cond, x_init, return_trajectory)

        policy.sample = spy
        rng = torch.Generator().manual_seed(17)
        plan = policy.plan(history, rng)
        assert plan.shape == (T_P, ACTION_DIM), arm
        # Exactly one T_p x 2 Gaussian was drawn ...
        assert torch.equal(rng.get_state(), expected_state), arm
        # ... and the student's x_T is the teacher's x_0 = sigma_max z.
        assert len(seen) == 1
        assert torch.equal(seen[0], EDM.sigma_max * expected_noise), arm
        assert torch.equal(
            policy.draw_prior(1, torch.Generator().manual_seed(17)), seen[0]
        )


def test_policy_act_is_the_executed_slice_of_policy_plan():
    arms, _, _ = make_policies()
    obs_rng = np.random.default_rng(1)
    history = [fake_obs(obs_rng), fake_obs(obs_rng)]
    for arm in ("T-H18", "T-E4", "S-1"):
        policy = arms[arm]
        plan = policy.plan(history, torch.Generator().manual_seed(3))
        act = policy.act(history, torch.Generator().manual_seed(3))
        assert act.shape == (T_A, ACTION_DIM)
        assert np.array_equal(act, plan[T_O - 1 : T_O - 1 + T_A])
        assert plan.min() >= 0.0 and plan.max() <= 512.0  # clipped, then un-normalized
        batched = policy.plan_from_noise(
            [history], policy.draw_prior(1, torch.Generator().manual_seed(3))
        )
        assert np.array_equal(batched[0], plan)


def test_student_prior_scale_changes_only_the_scale_of_the_draw():
    arms, teacher, student = make_policies()
    cfg = tiny_config()
    cfg.student.prior_scale = 1.0  # CP's reduced-variance initialisation
    scaled = build_arm_policy("S-1", teacher, env_normalizers(), cfg, "cpu", student)
    default = arms["S-1"].draw_prior(1, torch.Generator().manual_seed(5))
    unit = scaled.draw_prior(1, torch.Generator().manual_seed(5))
    assert torch.allclose(default, EDM.sigma_max * unit)


@pytest.mark.parametrize("output_gain", [1.0, 30.0])
def test_warm_started_plan_is_within_the_bound_of_arm_t1(output_gain):
    arms, teacher, _ = make_policies(output_gain)
    obs_rng = np.random.default_rng(2)
    histories = [[fake_obs(obs_rng), fake_obs(obs_rng)] for _ in range(12)]
    result = compare_plans(
        arms["S-1"], arms["T-1"], histories, torch.Generator().manual_seed(0), 5
    )
    assert result["passed"] and result["n_coordinates_over_tolerance"] == 0
    assert result["n_windows"] == 12
    assert result["n_coordinates"] == 12 * T_P * ACTION_DIM
    assert result["max_excess_over_bound"] <= GATE_FLOAT_TOLERANCE
    # The bound is (sigma_min / sigma_max) |x_T - D|, far below the plan scale.
    assert 0 < result["max_bound"] < 0.1
    if output_gain > 1.0:
        assert result["n_coordinates_with_active_clipping"] > 0


def test_plan_comparison_detects_a_student_that_is_not_warm_started():
    arms, teacher, student = make_policies()
    with torch.no_grad():
        student.unet.last_layer_weight.add_(0.5)
    obs_rng = np.random.default_rng(3)
    histories = [[fake_obs(obs_rng), fake_obs(obs_rng)] for _ in range(4)]
    result = compare_plans(
        arms["S-1"], arms["T-1"], histories, torch.Generator().manual_seed(0), 4
    )
    assert not result["passed"] and result["n_coordinates_over_tolerance"] > 0


# ----- stage-4 review regressions: the gate must not pass vacuously -------------------
def gate_inputs(output_gain: float = 30.0, n_histories: int = 3):
    arms, _, _ = make_policies(output_gain)
    obs_rng = np.random.default_rng(4)
    histories = [[fake_obs(obs_rng), fake_obs(obs_rng)] for _ in range(n_histories)]
    return arms["S-1"], arms["T-1"], histories


def test_gate_fails_on_nan_student_output():
    student, reference, histories = gate_inputs()
    student.sample = lambda cond, x_init, return_trajectory=False: torch.full_like(
        x_init, float("nan")
    )
    result = compare_plans(
        student, reference, histories, torch.Generator().manual_seed(0), 2
    )
    assert result["passed"] is False
    assert result["n_coordinates_non_finite"] == result["n_coordinates"] == 3 * 32
    assert "non_finite_values" in result["failure_reasons"]
    # Nothing finite was compared, and the record stays valid JSON.
    assert result["max_excess_over_bound"] is None
    json.dumps(result, allow_nan=False)


def test_gate_fails_on_infinite_student_output_that_clipping_would_hide():
    student, reference, histories = gate_inputs()
    reference_sample = reference.sample

    def infinite_where_reference_is_clipped(cond, x_init, return_trajectory=False):
        raw = reference_sample(cond, x_init)
        saturated = raw.clamp(-1.0, 1.0) == 1.0  # the reference's clipped plan is 1
        return torch.where(saturated, torch.full_like(raw, float("inf")), raw)

    student.sample = infinite_where_reference_is_clipped
    result = compare_plans(
        student, reference, histories, torch.Generator().manual_seed(0), 2
    )
    # After clipping, +inf equals the reference's clipped value 1: the clipped
    # plans agree exactly, so only the check of the raw prediction can fail.
    assert result["max_abs_plan_difference"] == 0.0
    assert result["n_coordinates_non_finite"] > 0
    assert result["passed"] is False
    assert result["failure_reasons"] == ["non_finite_values"]
    json.dumps(result, allow_nan=False)


def test_gate_fails_on_non_finite_teacher_denoiser():
    student, reference, histories = gate_inputs(output_gain=1.0)
    with torch.no_grad():
        reference.net.unet.last_layer_weight.fill_(float("inf"))
    result = compare_plans(
        student, reference, histories, torch.Generator().manual_seed(0), 3
    )
    assert result["passed"] is False
    assert "non_finite_values" in result["failure_reasons"]


def test_gate_refuses_to_compare_nothing():
    student, reference, histories = gate_inputs(n_histories=2)
    with pytest.raises(ValueError, match="at least one observation history"):
        compare_plans(student, reference, [], torch.Generator().manual_seed(0), 2)
    with pytest.raises(ValueError, match="batch_size"):
        compare_plans(
            student, reference, histories, torch.Generator().manual_seed(0), 0
        )


def test_gate_result_of_a_valid_comparison_names_no_failure():
    student, reference, histories = gate_inputs()
    result = compare_plans(
        student, reference, histories, torch.Generator().manual_seed(0), 2
    )
    assert result["passed"] is True and result["failure_reasons"] == []
    assert result["n_coordinates_non_finite"] == 0
    assert result["n_coordinates"] == 3 * 32
    json.dumps(result, allow_nan=False)
