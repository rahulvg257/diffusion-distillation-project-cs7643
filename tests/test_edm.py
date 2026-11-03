"""EDM preconditioning identities, Heun sampler accuracy, clipping and EMA decay."""

import math

import pytest
import torch

from diff_dist.config import EDMConfig, EMAConfig, LossConfig
from diff_dist.models.edm import (
    EDMDenoiser,
    clipped,
    edm_loss,
    ema_decay,
    heun_sample,
    karras_sigmas,
    loss_weight,
    precondition_coeffs,
    pseudo_huber_constant,
)

SIGMA_DATA = 0.5
EDM = EDMConfig()
HEUN_STEP_COUNTS = (8, 16, 32, 64, 128)
SECOND_ORDER_RATIO = 4.0


def analytic_solution(sigma: torch.Tensor, x0: float, sigma_max: float) -> torch.Tensor:
    """Exact probability-flow solution for a Gaussian with the unclipped denoiser."""
    return x0 * torch.sqrt((sigma**2 + SIGMA_DATA**2) / (sigma_max**2 + SIGMA_DATA**2))


def gaussian_denoiser(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return x * SIGMA_DATA**2 / (SIGMA_DATA**2 + sigma[:, None] ** 2)


def test_precondition_identities_on_log_grid():
    sigma = torch.logspace(-3, 2, 50, dtype=torch.float64)
    c_skip, c_out, c_in, c_noise = precondition_coeffs(sigma, SIGMA_DATA)
    assert torch.allclose(
        loss_weight(sigma, SIGMA_DATA) * c_out**2, torch.ones_like(sigma)
    )
    assert torch.allclose(c_in**2 * (sigma**2 + SIGMA_DATA**2), torch.ones_like(sigma))
    assert torch.allclose(c_noise, sigma.log() / 4)


def test_precondition_limits():
    tiny = torch.tensor([1e-8], dtype=torch.float64)
    huge = torch.tensor([1e8], dtype=torch.float64)
    c_skip_tiny, c_out_tiny, _, _ = precondition_coeffs(tiny, SIGMA_DATA)
    c_skip_huge, _, _, _ = precondition_coeffs(huge, SIGMA_DATA)
    assert c_skip_tiny.item() == pytest.approx(1.0, abs=1e-12)
    assert c_out_tiny.item() == pytest.approx(0.0, abs=1e-8)
    assert c_skip_huge.item() == pytest.approx(0.0, abs=1e-12)


def test_denoiser_with_zero_network_is_c_skip_x():
    class ZeroNet(torch.nn.Module):
        def forward(self, x, c_noise, global_cond):
            return torch.zeros_like(x)

    denoiser = EDMDenoiser(ZeroNet(), SIGMA_DATA)
    x = torch.randn(3, 16, 2, generator=torch.Generator().manual_seed(0))
    sigma = torch.tensor([0.1, 1.0, 10.0])
    c_skip = precondition_coeffs(sigma, SIGMA_DATA)[0]
    assert torch.allclose(
        denoiser(x, sigma, torch.zeros(3, 4)), c_skip[:, None, None] * x
    )


def test_karras_schedule_endpoints_and_single_step():
    sigmas = karras_sigmas(18, EDM)
    assert sigmas.shape == (19,)
    assert sigmas[0].item() == pytest.approx(EDM.sigma_max)
    assert sigmas[-2].item() == pytest.approx(EDM.sigma_min)
    assert sigmas[-1].item() == 0.0
    assert torch.all(sigmas[:-1] > sigmas[1:])
    single = karras_sigmas(1, EDM)
    assert single.tolist() == [EDM.sigma_max, 0.0]


def test_heun_second_order_convergence_at_sigma_min():
    x_init = torch.ones(1, 1, dtype=torch.float64)
    errors = []
    for n in HEUN_STEP_COUNTS:
        sigmas = karras_sigmas(n, EDM)
        trajectory = heun_sample(
            gaussian_denoiser, x_init, sigmas, return_trajectory=True
        )
        x_before_final = trajectory[n - 1]
        exact = analytic_solution(sigmas[n - 1], 1.0, EDM.sigma_max)
        errors.append(abs(x_before_final.item() - exact.item()))
    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    for ratio in ratios:
        assert ratio > SECOND_ORDER_RATIO * 0.97, ratios
    assert all(a > b for a, b in zip(ratios, ratios[1:])), ratios
    assert ratios[-1] < 4.5, ratios


def test_heun_reaches_exact_terminal_value():
    x_init = torch.ones(1, 1, dtype=torch.float64)
    sigmas = karras_sigmas(1000, EDM)
    x_final = heun_sample(gaussian_denoiser, x_init, sigmas)
    exact = SIGMA_DATA / math.sqrt(EDM.sigma_max**2 + SIGMA_DATA**2)
    assert exact == pytest.approx(0.00625, abs=1e-5)
    assert abs(x_final.item() - exact) < 1e-6


OUT_OF_RANGE_TARGET = 3.0
OUT_OF_RANGE_SIGMA_SWITCH = 1.0
LATE_CONTRACTION = 0.5


def out_of_range_denoiser(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Predicts 3.0 (outside [-1, 1]) at high noise, then contracts the state.

    The late contraction makes the terminal value depend on the trajectory, so
    clipping at every evaluation changes the result even after a final clip.
    """
    high = (sigma > OUT_OF_RANGE_SIGMA_SWITCH)[:, None]
    return torch.where(
        high, torch.full_like(x, OUT_OF_RANGE_TARGET), LATE_CONTRACTION * x
    )


def test_clipped_denoiser_bounds_and_equivalence():
    def unbounded(x, sigma):
        return 3.0 * x

    x = torch.tensor([[0.1, -0.5, 0.9]])
    sigma = torch.tensor([1.0])
    assert torch.all(clipped(unbounded)(x, sigma).abs() <= 1.0)
    sigmas = karras_sigmas(8, EDM)
    x_init = 0.3 * torch.ones(1, 1, dtype=torch.float64)
    # The Gaussian denoiser contracts toward 0, so no evaluation hits the bound.
    plain = heun_sample(gaussian_denoiser, x_init, sigmas)
    clipped_result = heun_sample(clipped(gaussian_denoiser), x_init, sigmas)
    assert torch.equal(plain, clipped_result)


def test_sampler_clipping_changes_result_when_denoiser_leaves_range():
    sigmas = karras_sigmas(8, EDM)
    x_init = torch.zeros(1, 1, dtype=torch.float64)
    unclipped = heun_sample(
        out_of_range_denoiser, x_init, sigmas, return_trajectory=True
    )
    clipped_traj = heun_sample(
        clipped(out_of_range_denoiser), x_init, sigmas, return_trajectory=True
    )
    # High-noise phase: the unclipped ODE heads toward 3, the clipped one toward 1.
    assert unclipped[1].item() > 1.0
    assert clipped_traj[1].item() <= 1.0
    assert not torch.allclose(unclipped[-1], clipped_traj[-1])
    assert abs(unclipped[-1].item()) < 1.0 and abs(clipped_traj[-1].item()) < 1.0


def test_ema_decay_sequence():
    cfg = EMAConfig()
    decays = [ema_decay(n, cfg) for n in range(5)]
    expected = [0.0, 0.0, 0.405396, 0.561309, 0.646447]
    assert decays == pytest.approx(expected, abs=1e-6)
    assert ema_decay(10**9, cfg) == cfg.max_value


def test_pseudo_huber_loss_matches_formula():
    cfg = LossConfig()
    gen = torch.Generator().manual_seed(1)
    pred = torch.randn(4, 16, 2, generator=gen)
    target = torch.randn(4, 16, 2, generator=gen)
    sigma = torch.tensor([0.05, 0.5, 2.0, 30.0])
    c_h = pseudo_huber_constant(cfg, 32)
    assert c_h == pytest.approx(0.00054 * math.sqrt(32))
    residual = ((pred - target) ** 2).sum(dim=(1, 2))
    expected = (
        loss_weight(sigma, SIGMA_DATA) * (torch.sqrt(residual + c_h**2) - c_h)
    ).mean()
    assert edm_loss(pred, target, sigma, SIGMA_DATA, cfg).item() == pytest.approx(
        expected.item(), rel=1e-5
    )
    l2 = edm_loss(pred, target, sigma, SIGMA_DATA, LossConfig(distance="l2"))
    assert l2.item() == pytest.approx(
        (loss_weight(sigma, SIGMA_DATA) * residual).mean().item()
    )
