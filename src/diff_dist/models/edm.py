"""EDM machinery (Karras et al., 2022): preconditioning, noise sampling, loss, EMA
decay and the deterministic Heun sampler (spec Secs. 3.3-5).

Final stage: :func:`heun_step` (final Alg. 2) is factored out of
:func:`heun_sample` and :func:`euler_sample` (final Alg. 6) is the first-order
few-step control.

Action tensors are ``(B, T_p, 2)`` throughout; the raw network is channel-first
and the wrapper transposes at the boundary.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn

from diff_dist.config import EDMConfig, EMAConfig, LossConfig

NOISE_COORD_SCALE = 0.25  # c_noise(sigma) = ln(sigma) / 4
CLIP_MIN = -1.0
CLIP_MAX = 1.0

DenoiseFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def precondition_coeffs(
    sigma: torch.Tensor, sigma_data: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(c_skip, c_out, c_in, c_noise)`` for a ``(B,)`` tensor of sigmas."""
    var = sigma**2 + sigma_data**2
    c_skip = sigma_data**2 / var
    c_out = sigma * sigma_data / var.sqrt()
    c_in = 1.0 / var.sqrt()
    c_noise = NOISE_COORD_SCALE * sigma.log()
    return c_skip, c_out, c_in, c_noise


def loss_weight(sigma: torch.Tensor, sigma_data: float) -> torch.Tensor:
    """``lambda(sigma) = (sigma^2 + sigma_data^2) / (sigma * sigma_data)^2``."""
    return (sigma**2 + sigma_data**2) / (sigma * sigma_data) ** 2


class EDMDenoiser(nn.Module):
    """``D(x, sigma; c) = c_skip x + c_out F(c_in x, c_noise; c)`` on ``(B, T, C)``."""

    def __init__(self, network: nn.Module, sigma_data: float) -> None:
        super().__init__()
        self.network = network
        self.sigma_data = sigma_data

    def forward(
        self, x: torch.Tensor, sigma: torch.Tensor, global_cond: torch.Tensor
    ) -> torch.Tensor:
        c_skip, c_out, c_in, c_noise = precondition_coeffs(sigma, self.sigma_data)
        expand = (slice(None), None, None)
        raw = self.network((c_in[expand] * x).transpose(1, 2), c_noise, global_cond)
        return c_skip[expand] * x + c_out[expand] * raw.transpose(1, 2)


def sample_sigmas(
    batch: int, cfg: EDMConfig, rng: torch.Generator, device: torch.device | str
) -> torch.Tensor:
    """Draw ``ln sigma ~ N(P_mean, P_std^2)``, one sigma per sample."""
    log_sigma = cfg.p_mean + cfg.p_std * torch.randn(
        batch, generator=rng, device=device
    )
    return log_sigma.exp()


def pseudo_huber_constant(cfg: LossConfig, n_coords: int) -> float:
    """``c_h = factor * sqrt(D)`` with ``D`` the number of coordinates per sample."""
    return cfg.pseudo_huber_c_factor * math.sqrt(n_coords)


def sample_distance(
    prediction: torch.Tensor, target: torch.Tensor, loss_cfg: LossConfig
) -> torch.Tensor:
    """Per-sample distance ``d(prediction_b, target_b)`` of shape ``(B,)``.

    ``d`` is the vector pseudo-Huber distance ``sqrt(||r||^2 + c_h^2) - c_h`` over
    all coordinates of a sample (Song & Dhariwal, 2023), or squared L2. Shared by
    the teacher objective (M-Alg. 4) and the student losses (final Alg. 3).
    """
    squared_error = ((prediction - target) ** 2).flatten(1).sum(dim=1)
    if loss_cfg.distance == "pseudo_huber":
        c_h = pseudo_huber_constant(loss_cfg, prediction[0].numel())
        return torch.sqrt(squared_error + c_h**2) - c_h
    if loss_cfg.distance == "l2":
        return squared_error
    raise ValueError(f"Unknown loss distance '{loss_cfg.distance}'")


def edm_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    sigma: torch.Tensor,
    sigma_data: float,
    loss_cfg: LossConfig,
) -> torch.Tensor:
    """Weighted denoising loss ``mean_b lambda(sigma_b) d(D_b, A_b)`` (Alg. 4).

    ``d`` is the vector pseudo-Huber distance ``sqrt(||r||^2 + c_h^2) - c_h`` over
    all coordinates of a sample (Song & Dhariwal, 2023), or squared L2.
    """
    distance = sample_distance(prediction, target, loss_cfg)
    return (loss_weight(sigma, sigma_data) * distance).mean()


def ema_decay(step: int, cfg: EMAConfig) -> float:
    """Diffusion Policy ``EMAModel.get_decay``: ``1 - (1 + q / inv_gamma)^-power``."""
    q = max(0, step - cfg.update_after_step - 1)
    if q <= 0:
        return 0.0
    value = 1.0 - (1.0 + q / cfg.inv_gamma) ** (-cfg.power)
    return max(cfg.min_value, min(value, cfg.max_value))


@torch.no_grad()
def ema_update(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """``ema <- decay * ema + (1 - decay) * raw`` for trainable params; copy the rest."""
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        if param.requires_grad:
            ema_param.lerp_(param, 1.0 - decay)
        else:
            ema_param.copy_(param)
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
        ema_buffer.copy_(buffer)


def karras_sigmas(num_steps: int, cfg: EDMConfig) -> torch.Tensor:
    """Noise levels ``t_0 > ... > t_{N-1}`` plus terminal ``t_N = 0`` (``N + 1`` values).

    Computed in float64 on the CPU; the sampler casts each level to the sample's
    device and dtype. ``N = 1`` uses ``t_0 = sigma_max`` (the Karras formula needs
    ``N > 1``).
    """
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1")
    if num_steps == 1:
        levels = torch.tensor([cfg.sigma_max], dtype=torch.float64)
    else:
        ramp = torch.linspace(0.0, 1.0, num_steps, dtype=torch.float64)
        max_root = cfg.sigma_max ** (1.0 / cfg.rho)
        min_root = cfg.sigma_min ** (1.0 / cfg.rho)
        levels = (max_root + ramp * (min_root - max_root)) ** cfg.rho
    return torch.cat([levels, torch.zeros(1, dtype=torch.float64)])


def sample_prior(
    shape: tuple[int, ...],
    sigma_max: float,
    rng: torch.Generator,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """``x_0 ~ N(0, sigma_max^2 I)`` from an explicit generator."""
    return sigma_max * torch.randn(shape, generator=rng, device=device, dtype=dtype)


def clipped(denoise: DenoiseFn) -> DenoiseFn:
    """Sampling-time denoiser ``clip(D, -1, 1)`` applied at every evaluation."""

    def denoise_clipped(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return denoise(x, sigma).clamp(CLIP_MIN, CLIP_MAX)

    return denoise_clipped


def heun_sample(
    denoise: DenoiseFn,
    x_init: torch.Tensor,
    sigmas: torch.Tensor,
    return_trajectory: bool = False,
) -> torch.Tensor | list[torch.Tensor]:
    """Alg. 5: deterministic Heun integration of ``dx/dsigma = (x - D(x, sigma)) / sigma``.

    ``denoise(x, sigma)`` takes a ``(B,)`` sigma tensor. ``sigmas`` holds the
    ``N + 1`` levels from :func:`karras_sigmas`. The final step to ``sigma = 0`` is
    Euler only, giving ``2N - 1`` network evaluations. Returns ``x_N`` or, with
    ``return_trajectory``, the list ``[x_0, ..., x_N]``.
    """
    batch = x_init.shape[0]
    x = x_init
    trajectory = [x]
    for i in range(sigmas.shape[0] - 1):
        t_cur = sigmas[i].to(device=x.device, dtype=x.dtype)
        t_next = sigmas[i + 1].to(device=x.device, dtype=x.dtype)
        sigma_cur = t_cur.expand(batch)
        if t_next != 0:
            x = heun_step(denoise, x, sigma_cur, t_next.expand(batch))
        else:
            x = euler_step(denoise, x, sigma_cur, t_next.expand(batch))
        trajectory.append(x)
    return trajectory if return_trajectory else x


def _per_sample(level: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Reshape a ``(B,)`` level tensor so that it broadcasts over ``x``'s other axes."""
    return level.reshape(-1, *([1] * (x.dim() - 1)))


def euler_step(
    denoise: DenoiseFn, x: torch.Tensor, t: torch.Tensor, u: torch.Tensor
) -> torch.Tensor:
    """One Euler step ``x + (u - t) (x - D(x, t)) / t`` with per-sample ``(B,)`` levels.

    This is the predictor of M-Alg. 5 (lines 7-8) and the update of final Alg. 6;
    ``u`` may be 0 (the terminal step). One network evaluation.
    """
    t_b = _per_sample(t, x)
    u_b = _per_sample(u, x)
    slope = (x - denoise(x, t)) / t_b
    return x + (u_b - t_b) * slope


def heun_step(
    denoise: DenoiseFn, x: torch.Tensor, t: torch.Tensor, u: torch.Tensor
) -> torch.Tensor:
    """Final Alg. 2 (``HeunStep``): one Heun step from level ``t`` to ``u > 0``.

    ``t`` and ``u`` are per-sample ``(B,)`` levels with ``t > u > 0``. The
    arithmetic (order of operations included) is that of M-Alg. 5, lines 7-11,
    so chaining this over the Karras grid reproduces :func:`heun_sample` bit for
    bit. ``denoise`` must already be the sampling-time (clipped) denoiser where
    the teacher supplies an ODE step (M-Sec. 3.3). Two network evaluations.
    """
    t_b = _per_sample(t, x)
    u_b = _per_sample(u, x)
    slope = (x - denoise(x, t)) / t_b
    x_next = x + (u_b - t_b) * slope
    slope_next = (x_next - denoise(x_next, u)) / u_b
    return x + (u_b - t_b) * 0.5 * (slope + slope_next)


def euler_sample(
    denoise: DenoiseFn,
    x_init: torch.Tensor,
    sigmas: torch.Tensor,
    return_trajectory: bool = False,
) -> torch.Tensor | list[torch.Tensor]:
    """Final Alg. 6 (``EulerSample``): first-order sampler on the Karras grid.

    ``sigmas`` holds the ``N + 1`` levels of :func:`karras_sigmas` (terminal 0
    included), exactly as for :func:`heun_sample`; ``denoise(x, sigma)`` takes a
    ``(B,)`` sigma tensor and is the clipped denoiser when the sampler serves as
    the few-step teacher control. ``N`` network evaluations. Returns ``x_N`` or,
    with ``return_trajectory``, the list ``[x_0, ..., x_N]``.
    """
    batch = x_init.shape[0]
    x = x_init
    trajectory = [x]
    for i in range(sigmas.shape[0] - 1):
        t_cur = sigmas[i].to(device=x.device, dtype=x.dtype)
        t_next = sigmas[i + 1].to(device=x.device, dtype=x.dtype)
        x = euler_step(denoise, x, t_cur.expand(batch), t_next.expand(batch))
        trajectory.append(x)
    return trajectory if return_trajectory else x
