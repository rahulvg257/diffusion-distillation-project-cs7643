"""Consistency-trajectory student (Kim et al., 2024; Prasad et al., 2024).

Implements, from ``docs/pseudocode/final/final_pusht_ctm_student_recovery.tex``:
the jump parameterization (final Eqs. 1-2), ``WarmStart`` (final Alg. 1), the
distillation grid and the time samplers (final Sec. 3.1, Alg. 3 line 9), the
student loss (final Alg. 3) and the balanced backward pass (final Eq. 3 with the
"Computation" paragraph of final Sec. 3.3).

Action tensors are ``(B, T_p, 2)`` throughout, as in :mod:`diff_dist.models.edm`;
the raw network is channel-first and the wrapper transposes at the boundary.
Noise levels are per-sample ``(B,)`` tensors named ``t`` (start), ``u`` (adjacent
level below ``t``) and ``s`` (stop), with ``t > u >= s >= sigma_min``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from diff_dist.config import (
    DSM_TARGET_DIAGONAL,
    DSM_TARGET_JUMP_TO_MIN,
    DSM_WEIGHT_ADAPTIVE,
    EDMConfig,
    LossConfig,
    StudentConfig,
)
from diff_dist.models.edm import (
    NOISE_COORD_SCALE,
    edm_loss,
    karras_sigmas,
    precondition_coeffs,
    sample_distance,
    sample_sigmas,
)
from diff_dist.models.unet1d import NO_DROPOUT, UNet1D

# (x, start level, stop level) -> x at the stop level; conditioning, weights and
# dropout are bound by the caller.
JumpFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]

# Suffix of the FiLM ``Linear`` weight inside every residual block (final Alg. 1,
# line 7): the only tensors whose shape differs between teacher and student.
FILM_WEIGHT_SUFFIX = "film.1.weight"
# WarmStart identity check (final Alg. 1, line 8): batch of random inputs and the
# float32 tolerance of ``|F_student - F_teacher| <= ATOL + RTOL * max|F_teacher|``.
# The two networks differ only by exact-zero FiLM columns, so the deviation is
# summation-order rounding of the widened matrix product.
WARM_START_CHECK_BATCH = 4
WARM_START_RTOL = 1.0e-4
WARM_START_ATOL = 1.0e-5


class CTMJump(nn.Module):
    """Student jump ``G`` (final Eq. 2) around the denoiser-like ``g`` (final Eq. 1).

    ``g(x, t, s; c) = c_skip(t) x + c_out(t) F(c_in(t) x, c_noise(t), c_noise(s); c)``
    with the teacher's EDM coefficients, and
    ``G(x, t, s; c) = (s / t) x + (1 - s / t) g(x, t, s; c)``.
    """

    def __init__(self, network: nn.Module, sigma_data: float) -> None:
        super().__init__()
        self.network = network
        self.sigma_data = sigma_data

    def denoise(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        s: torch.Tensor,
        global_cond: torch.Tensor,
        dropout_rate: float = NO_DROPOUT,
        dropout_rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        """``g(x, t, s; c)`` of final Eq. 1; defined for every ``t, s > 0``."""
        c_skip, c_out, c_in, c_noise = precondition_coeffs(t, self.sigma_data)
        c_noise_stop = NOISE_COORD_SCALE * s.log()
        expand = (slice(None), None, None)
        raw = self.network(
            (c_in[expand] * x).transpose(1, 2),
            c_noise,
            global_cond,
            c_noise_stop,
            dropout_rate,
            dropout_rng,
        )
        return c_skip[expand] * x + c_out[expand] * raw.transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        s: torch.Tensor,
        global_cond: torch.Tensor,
        dropout_rate: float = NO_DROPOUT,
        dropout_rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        """``G(x, t, s; c)`` of final Eq. 2, for ``sigma_min <= s <= t <= sigma_max``.

        With ``s == t`` the ratio is exactly 1 and the result is exactly ``x``.
        The output is not clipped; the caller clips at inference (final Alg. 5).
        """
        ratio = (s / t)[:, None, None]
        g = self.denoise(x, t, s, global_cond, dropout_rate, dropout_rng)
        return ratio * x + (1.0 - ratio) * g


def warm_start_state(
    teacher_state: dict[str, torch.Tensor],
    student_state: dict[str, torch.Tensor],
    noise_embed_dim: int,
) -> dict[str, torch.Tensor]:
    """State dict of the warm-started student U-Net (final Alg. 1, lines 6-7).

    Every tensor whose shape is unchanged is copied. Each FiLM weight
    ``W`` of shape ``(2C, E + G)`` becomes ``[W[:, :E] | 0 | W[:, E:]]`` of shape
    ``(2C, 2E + G)``, with ``E = noise_embed_dim``: the columns that read the
    stop-level embedding start at zero.
    """
    if set(teacher_state) != set(student_state):
        raise ValueError(
            "Teacher and student U-Nets have different parameter names: "
            f"{sorted(set(teacher_state) ^ set(student_state))}"
        )
    warm: dict[str, torch.Tensor] = {}
    for name, target in student_state.items():
        source = teacher_state[name]
        if source.shape == target.shape:
            warm[name] = source.detach().clone()
            continue
        expected = (source.shape[0], source.shape[1] + noise_embed_dim)
        if not name.endswith(FILM_WEIGHT_SUFFIX) or tuple(target.shape) != expected:
            raise ValueError(
                f"Cannot warm-start '{name}': teacher shape {tuple(source.shape)}, "
                f"student shape {tuple(target.shape)}"
            )
        zeros = source.new_zeros(source.shape[0], noise_embed_dim)
        warm[name] = torch.cat(
            [source[:, :noise_embed_dim], zeros, source[:, noise_embed_dim:]], dim=1
        )
    return warm


@torch.no_grad()
def warm_start(
    student_unet: UNet1D,
    teacher_unet: UNet1D,
    horizon: int,
    check_rng: torch.Generator,
) -> float:
    """``WarmStart`` (final Alg. 1): initialise the student from the teacher.

    After copying (:func:`warm_start_state`) the identity of line 8 is asserted
    with dropout off: ``F_student(x, a, b, c) = F_teacher(x, a, c)`` to float
    tolerance for random ``x, a, b, c`` drawn from ``check_rng`` (a generator on
    the networks' device). ``horizon`` is the sequence length ``T_p`` of the
    check inputs. Returns the largest absolute deviation observed.
    """
    if not student_unet.stop_level_input or teacher_unet.stop_level_input:
        raise ValueError("warm_start needs a stop-level student and a plain teacher")
    embed_dim = teacher_unet.noise_embed_dim
    student_unet.load_state_dict(
        warm_start_state(
            teacher_unet.state_dict(), student_unet.state_dict(), embed_dim
        )
    )
    final_conv = teacher_unet.last_layer_weight
    device = final_conv.device
    input_dim = final_conv.shape[0]
    film_inputs = teacher_unet.mid_modules[0].film[-1].in_features
    shape = (WARM_START_CHECK_BATCH, input_dim, horizon)
    x = torch.randn(shape, generator=check_rng, device=device)
    start = torch.randn(WARM_START_CHECK_BATCH, generator=check_rng, device=device)
    stop = torch.randn(WARM_START_CHECK_BATCH, generator=check_rng, device=device)
    cond = torch.randn(
        (WARM_START_CHECK_BATCH, film_inputs - embed_dim),
        generator=check_rng,
        device=device,
    )
    reference = teacher_unet(x, start, cond)
    warm = student_unet(x, start, cond, stop)
    deviation = float((warm - reference).abs().max())
    tolerance = WARM_START_ATOL + WARM_START_RTOL * float(reference.abs().max())
    if not deviation <= tolerance:
        raise RuntimeError(
            f"Warm-start identity violated: max |F_student - F_teacher| = "
            f"{deviation:.3e} exceeds the tolerance {tolerance:.3e}"
        )
    return deviation


def distillation_levels(n_levels: int, cfg: EDMConfig) -> torch.Tensor:
    """Distillation grid ``t_0 = sigma_max > ... > t_{M-1} = sigma_min`` (final Sec. 3.1).

    The ``M = n_levels`` Karras levels of the teacher's sampler (M-Alg. 5)
    without the terminal 0, as float64 on the CPU.
    """
    if n_levels < 2:
        raise ValueError(f"The distillation grid needs >= 2 levels, got {n_levels}")
    return karras_sigmas(n_levels, cfg)[:-1]


def sample_level_indices(
    batch: int, n_levels: int, rng: torch.Generator, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample grid indices ``(n, m)`` of final Sec. 3.1.

    ``n ~ U{0, ..., M-2}`` and ``m ~ U{n+1, ..., M-1}``, so that ``t = t_n``,
    ``u = t_{n+1}`` and ``s = t_m`` satisfy ``t > u >= s >= sigma_min``. ``m`` is
    drawn exactly uniformly with a multinomial over the admissible indices.
    """
    n = torch.randint(0, n_levels - 1, (batch,), generator=rng, device=device)
    index = torch.arange(n_levels, device=device)
    admissible = (index[None, :] > n[:, None]).to(torch.float32)
    m = torch.multinomial(admissible, 1, generator=rng).squeeze(1)
    return n, m


def dsm_ramp_time(xi: torch.Tensor | float, cfg: EDMConfig) -> torch.Tensor | float:
    """Karras-ramp time ``(smax^(1/rho) + xi (smin^(1/rho) - smax^(1/rho)))^rho``."""
    max_root = cfg.sigma_max ** (1.0 / cfg.rho)
    min_root = cfg.sigma_min ** (1.0 / cfg.rho)
    return (max_root + xi * (min_root - max_root)) ** cfg.rho


def sample_dsm_times(
    batch: int,
    cfg: EDMConfig,
    ramp_max: float,
    rng: torch.Generator,
    device: torch.device | str,
) -> torch.Tensor:
    """Noise levels ``t'`` of the denoising term (final Alg. 3, line 9).

    The first ``ceil(B / 2)`` samples lie on the Karras ramp with
    ``xi ~ U[0, ramp_max]``; the remaining ones are log-normal,
    ``ln t' ~ N(P_mean, P_std^2)``, exactly the teacher's training distribution
    (M-Alg. 4) and, like it, not clamped to the grid range.
    """
    n_ramp = math.ceil(batch / 2)
    xi = ramp_max * torch.rand(n_ramp, generator=rng, device=device)
    ramp_times = dsm_ramp_time(xi, cfg)
    lognormal_times = sample_sigmas(batch - n_ramp, cfg, rng, device)
    return torch.cat([ramp_times, lognormal_times])


@dataclass
class StudentLossOutput:
    """Losses of final Alg. 3 and the discrepancy diagnostics of final Sec. 3.3.

    ``loss_ctm`` is also the batch mean of ``d(x_est, x_tgt)``;
    ``step_discrepancy`` is the batch mean of ``d(x_s^(t), x_s^(u))`` (no
    gradient). Their ratio, formed offline, is the stochastic discrepancy ratio.
    """

    loss_ctm: torch.Tensor
    loss_dsm: torch.Tensor
    step_discrepancy: torch.Tensor


def student_loss(
    actions: torch.Tensor,
    student_jump: JumpFn,
    student_denoise: JumpFn,
    target_jump: JumpFn,
    teacher_step: JumpFn,
    levels: torch.Tensor,
    edm_cfg: EDMConfig,
    loss_cfg: LossConfig,
    student_cfg: StudentConfig,
    rng: torch.Generator,
) -> StudentLossOutput:
    """``StudentLoss`` (final Alg. 3) for one minibatch of normalized actions.

    Arguments
    ---------
    actions: ``A`` of shape ``(B, T_p, 2)`` in ``[-1, 1]``.
    student_jump: ``G_phi(x, t, s)`` with the online weights (gradient enabled).
    student_denoise: ``g_phi(x, t, s)`` with the online weights (gradient enabled).
    target_jump: ``G_{phi^-}(x, t, s)``; its parameters must be frozen, but the
        call must stay differentiable with respect to ``x``.
    teacher_step: ``HeunStep`` of the clipped teacher from ``t`` to ``u``
        (final Alg. 2).
    levels: the ``(M,)`` distillation grid on ``actions``' device and dtype.
    rng: generator (on ``actions``' device) for the level indices, the noise and
        the DSM times, drawn in this order: ``n``, ``m``, ``epsilon``, ``xi``,
        log-normal times, ``epsilon'``.

    Gradient routing: only line 4 (``student_jump``) sends gradient into
    parameters; line 6 passes gradient through the transport's input; lines 3, 5
    and 7 run without gradient. No output is clipped.
    """
    batch = actions.shape[0]
    device = actions.device
    n_levels = levels.shape[0]
    sigma_min = levels[-1].expand(batch)

    # Consistency term (lines 1-8).
    n, m = sample_level_indices(batch, n_levels, rng, device)
    t, u, s = levels[n], levels[n + 1], levels[m]
    noise = torch.randn(
        actions.shape, generator=rng, device=device, dtype=actions.dtype
    )
    x_t = actions + t[:, None, None] * noise
    with torch.no_grad():
        x_hat_u = teacher_step(x_t, t, u)
    x_s_from_t = student_jump(x_t, t, s)
    with torch.no_grad():
        x_s_from_u = target_jump(x_hat_u, u, s)
    x_est = target_jump(x_s_from_t, s, sigma_min)
    with torch.no_grad():
        x_tgt = target_jump(x_s_from_u, s, sigma_min)
        step_discrepancy = sample_distance(x_s_from_t, x_s_from_u, loss_cfg).mean()
    loss_ctm = sample_distance(x_est, x_tgt, loss_cfg).mean()

    # Denoising term (lines 9-11).
    dsm_times = sample_dsm_times(
        batch, edm_cfg, student_cfg.dsm_ramp_max, rng, device
    ).to(actions.dtype)
    if student_cfg.dsm_target == DSM_TARGET_JUMP_TO_MIN:
        # Final Eq. 2 is defined for s <= t only; the jump to sigma_min therefore
        # needs t' >= sigma_min, which the unclamped log-normal half can violate.
        dsm_times = torch.maximum(dsm_times, sigma_min)
    dsm_noise = torch.randn(
        actions.shape, generator=rng, device=device, dtype=actions.dtype
    )
    x_dsm = actions + dsm_times[:, None, None] * dsm_noise
    if student_cfg.dsm_target == DSM_TARGET_DIAGONAL:
        prediction = student_denoise(x_dsm, dsm_times, dsm_times)
    elif student_cfg.dsm_target == DSM_TARGET_JUMP_TO_MIN:
        prediction = student_jump(x_dsm, dsm_times, sigma_min)
    else:
        raise ValueError(f"Unknown student.dsm_target '{student_cfg.dsm_target}'")
    loss_dsm = edm_loss(prediction, actions, dsm_times, edm_cfg.sigma_data, loss_cfg)
    return StudentLossOutput(
        loss_ctm=loss_ctm, loss_dsm=loss_dsm, step_discrepancy=step_discrepancy
    )


@dataclass
class BalanceStats:
    """Quantities of final Eq. 3, all without gradient.

    ``weight`` is ``w``; the two norms are ``||g_C[phi_L]||`` and
    ``||g_D[phi_L]||`` of the *unweighted* losses at the last layer.
    """

    weight: torch.Tensor
    ctm_grad_norm: torch.Tensor
    dsm_grad_norm: torch.Tensor


def balanced_backward(
    loss_ctm: torch.Tensor,
    loss_dsm: torch.Tensor,
    module: nn.Module,
    last_layer_weight: nn.Parameter,
    student_cfg: StudentConfig,
) -> BalanceStats:
    """Leave ``alpha g_C + beta w g_D`` (final Eq. 3) in ``module``'s gradient buffers.

    Follows the "Computation" paragraph of final Sec. 3.3 step by step:

    0. zero the gradient buffers once;
    1. backward pass of the consistency loss (scaled by ``alpha``), then read and
       detach ``||g_C[phi_L]||``;
    2. ``torch.autograd.grad`` of the DSM loss with respect to ``phi_L`` only,
       retaining the graph and building no second-order graph, giving
       ``w = ||g_C[phi_L]|| / (||g_D[phi_L]|| + eps_w)`` (or the fixed weight of
       ``student.dsm_weight``);
    3. backward pass of ``beta w L_DSM`` with ``w`` detached, on the same DSM
       graph, accumulating into the buffers.

    Both losses must come from one forward computation of final Alg. 3; the DSM
    forward pass is not repeated.
    """
    alpha = student_cfg.ctm_scale
    beta = student_cfg.dsm_scale
    module.zero_grad(set_to_none=True)
    (alpha * loss_ctm).backward()
    if last_layer_weight.grad is None:
        raise RuntimeError("The consistency loss sent no gradient to the last layer")
    ctm_grad_norm = last_layer_weight.grad.detach().norm() / alpha
    (dsm_last_grad,) = torch.autograd.grad(
        loss_dsm, last_layer_weight, retain_graph=True, create_graph=False
    )
    dsm_grad_norm = dsm_last_grad.detach().norm()
    if student_cfg.dsm_weight == DSM_WEIGHT_ADAPTIVE:
        weight = ctm_grad_norm / (dsm_grad_norm + student_cfg.adaptive_weight_eps)
    else:
        weight = torch.full_like(ctm_grad_norm, float(student_cfg.dsm_weight))
    (beta * weight * loss_dsm).backward()
    return BalanceStats(
        weight=weight, ctm_grad_norm=ctm_grad_norm, dsm_grad_norm=dsm_grad_norm
    )


@torch.no_grad()
def update_target(target: nn.Module, online: nn.Module, decay: float) -> None:
    """``phi^- <- mu phi^- + (1 - mu) phi`` (final Sec. 3.3, "Target network").

    With ``mu = 0`` the online weights are copied exactly, so the target is the
    current student under stop-gradient.
    """
    for target_param, param in zip(target.parameters(), online.parameters()):
        if decay == 0.0:
            target_param.copy_(param)
        else:
            target_param.lerp_(param, 1.0 - decay)
    for target_buffer, buffer in zip(target.buffers(), online.buffers()):
        target_buffer.copy_(buffer)
