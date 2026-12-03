"""Teacher network container and the planning call PolicyAct (Alg. 6).

Final stage (final Sec. 4, "Policy interface"): the planning call is split into
``PolicyPlan`` (:meth:`Policy.plan`, the full ``T_p``-step plan in environment
units) and ``PolicyAct`` (:meth:`Policy.act`, its executed slice), with a sampler
choice among Heun-N, Euler-N and the one-jump student (final Algs. 5-6).
:class:`StudentNet` is the student network container.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from diff_dist.config import (
    ARM_SAMPLERS,
    SAMPLER_EULER,
    SAMPLER_HEUN,
    SAMPLER_KINDS,
    SAMPLER_STUDENT,
    Config,
)
from diff_dist.data.normalizer import LinearNormalizer
from diff_dist.data.pusht_dataset import ACTION_KEY, AGENT_POS_KEY
from diff_dist.models.ctm import CTMJump
from diff_dist.models.edm import (
    CLIP_MAX,
    CLIP_MIN,
    EDMDenoiser,
    clipped,
    euler_sample,
    heun_sample,
    karras_sigmas,
    sample_prior,
)
from diff_dist.models.encoder import ImageEncoder
from diff_dist.models.unet1d import UNet1D

ACTION_DIM = 2
AGENT_POS_DIM = 2
STUDENT_NUM_STEPS = 1  # final Alg. 5: one jump sigma_max -> sigma_min


def conditioning_dim(cfg: Config) -> int:
    """Length of ``c = [E(I_{t-1}), E(I_t), nu(p_{t-1}), nu(p_t)]`` (132 by default)."""
    return cfg.data.obs_horizon * (cfg.encoder.feature_dim + AGENT_POS_DIM)


class TeacherNet(nn.Module):
    """Encoder + raw U-Net + EDM-preconditioned denoiser, as one module for EMA."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.obs_horizon = cfg.data.obs_horizon
        self.pred_horizon = cfg.data.pred_horizon
        self.encoder = ImageEncoder(cfg.encoder, cfg.data.crop_size)
        self.cond_dim = self.obs_horizon * (cfg.encoder.feature_dim + AGENT_POS_DIM)
        self.unet = UNet1D(
            cfg.unet, input_dim=ACTION_DIM, global_cond_dim=self.cond_dim
        )
        self.denoiser = EDMDenoiser(self.unet, cfg.edm.sigma_data)

    def conditioning(
        self,
        images: torch.Tensor,
        agent_pos: torch.Tensor,
        train_mode: bool,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        """``c_t = [E(I_{t-1}), E(I_t), nu(p_{t-1}), nu(p_t)]`` for ``(B, T_o, ...)`` inputs.

        ``images`` are already scaled to ``[-1, 1]`` and ``agent_pos`` normalized.
        Both frames go through the encoder in one batched pass.
        """
        batch, horizon = images.shape[:2]
        if horizon != self.obs_horizon:
            raise ValueError(
                f"Expected {self.obs_horizon} observation frames, got {horizon}"
            )
        features = self.encoder(images.flatten(0, 1), train_mode, rng)
        features = features.reshape(batch, horizon * self.encoder.feature_dim)
        return torch.cat([features, agent_pos.reshape(batch, -1)], dim=-1)


class StudentNet(nn.Module):
    """Student action generator (final Alg. 1, Eqs. 1-2): stop-level U-Net + jump.

    The student has no encoder of its own: it is conditioned on the frozen
    teacher encoder's features (final Sec. 2.1), so teacher and student receive
    the identical conditioning vector for the same observation.
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        unet = UNet1D(
            cfg.unet,
            input_dim=ACTION_DIM,
            global_cond_dim=conditioning_dim(cfg),
            stop_level_input=True,
        )
        self.jump = CTMJump(unet, cfg.edm.sigma_data)

    @property
    def unet(self) -> UNet1D:
        """The raw stop-level network ``F_phi``."""
        return self.jump.network


def scale_env_image(image: torch.Tensor) -> torch.Tensor:
    """Env images arrive in ``[0, 1]``; training used ``2 * img / 255 - 1``."""
    return 2.0 * image - 1.0


def network_evaluations(sampler_kind: str, num_steps: int) -> int:
    """Network evaluations of one planning call (final Table 1, column NFE).

    Heun-N costs ``2N - 1`` (the terminal step is Euler only), Euler-N costs
    ``N`` and the student one.
    """
    if sampler_kind == SAMPLER_HEUN:
        return 2 * num_steps - 1
    if sampler_kind == SAMPLER_EULER:
        return num_steps
    if sampler_kind == SAMPLER_STUDENT:
        return STUDENT_NUM_STEPS
    raise ValueError(f"Unknown sampler kind '{sampler_kind}'")


class Policy:
    """Alg. 6: encode the observation history, Heun-sample, un-normalize, slice.

    Final stage: ``sampler_kind`` selects Heun-N (M-Alg. 5), Euler-N (final
    Alg. 6) or the one-jump student (final Alg. 5, needs ``student``). Every
    planning call draws exactly one Gaussian of the plan's shape from the rng,
    whatever the sampler, so paired trials stay aligned call by call.
    """

    def __init__(
        self,
        net: TeacherNet,
        normalizers: dict[str, LinearNormalizer],
        cfg: Config,
        device: torch.device | str,
        num_steps: int | None = None,
        clip_denoised: bool | None = None,
        sampler_kind: str | None = None,
        student: StudentNet | None = None,
    ) -> None:
        self.net = net.to(device).eval()
        self.normalizers = normalizers
        self.cfg = cfg
        self.device = torch.device(device)
        self.sampler_kind = cfg.sampler.kind if sampler_kind is None else sampler_kind
        if self.sampler_kind not in SAMPLER_KINDS:
            raise ValueError(
                f"sampler_kind must be one of {SAMPLER_KINDS}, "
                f"got '{self.sampler_kind}'"
            )
        self.clip_denoised = (
            cfg.sampler.clip_denoised if clip_denoised is None else clip_denoised
        )
        if self.sampler_kind == SAMPLER_STUDENT:
            if student is None:
                raise ValueError("The student sampler needs a StudentNet")
            self.student: StudentNet | None = student.to(device).eval()
            self.num_steps = STUDENT_NUM_STEPS
            prior_scale = cfg.student.prior_scale
            self.prior_std = cfg.edm.sigma_max if prior_scale is None else prior_scale
        else:
            self.student = None
            self.num_steps = cfg.sampler.num_steps if num_steps is None else num_steps
            self.prior_std = cfg.edm.sigma_max
        self.sigmas = karras_sigmas(self.num_steps, cfg.edm)
        self.nfe = network_evaluations(self.sampler_kind, self.num_steps)
        self.obs_horizon = cfg.data.obs_horizon
        self.pred_horizon = cfg.data.pred_horizon
        self.action_horizon = cfg.data.action_horizon

    @torch.no_grad()
    def encode(
        self, histories: Sequence[Sequence[dict[str, np.ndarray]]]
    ) -> torch.Tensor:
        """Conditioning ``(B, cond_dim)`` of ``B`` observation histories.

        Moves the frames to the device, applies ``2I - 1`` and the position
        normalizer, and encodes with the centre crop (evaluation mode of
        M-Alg. 2, selected by the explicit argument).
        """
        for history in histories:
            if len(history) != self.obs_horizon:
                raise ValueError(
                    f"Expected {self.obs_horizon} observations, got {len(history)}"
                )
        images = torch.from_numpy(
            np.stack([[obs["image"] for obs in history] for history in histories])
        ).to(self.device)
        agent_pos = torch.from_numpy(
            np.stack(
                [[obs["agent_pos"] for obs in history] for history in histories]
            ).astype(np.float32)
        ).to(self.device)
        images = scale_env_image(images)
        agent_pos = self.normalizers[AGENT_POS_KEY].normalize(agent_pos)
        return self.net.conditioning(images, agent_pos, train_mode=False)

    def draw_prior(self, batch: int, rng: torch.Generator) -> torch.Tensor:
        """The one Gaussian draw of a planning call: ``x ~ N(0, prior_std^2 I)``.

        ``prior_std`` is ``sigma_max`` for the teacher samplers (M-Alg. 5, line 5)
        and, by default, for the student (final Alg. 5, line 1), so for one
        generator state the student's ``x_T`` equals the teacher's ``x_0``.
        """
        shape = (batch, self.pred_horizon, ACTION_DIM)
        return sample_prior(shape, self.prior_std, rng, self.device)

    @torch.no_grad()
    def sample(
        self, cond: torch.Tensor, x_init: torch.Tensor, return_trajectory: bool = False
    ) -> torch.Tensor | list[torch.Tensor]:
        """Run the sampler from ``x_init``; normalized actions, not yet clipped.

        Returns the final sample ``(B, T_p, 2)`` or, with ``return_trajectory``,
        the list of iterates (``[x_T, G(x_T)]`` for the student).
        """
        if self.sampler_kind == SAMPLER_STUDENT:
            batch = x_init.shape[0]
            start = torch.full((batch,), self.cfg.edm.sigma_max, device=self.device)
            stop = torch.full((batch,), self.cfg.edm.sigma_min, device=self.device)
            jumped = self.student.jump(x_init, start, stop, cond)
            return [x_init, jumped] if return_trajectory else jumped

        def denoise(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
            return self.net.denoiser(x, sigma, cond)

        sampling_denoiser = clipped(denoise) if self.clip_denoised else denoise
        sampler = heun_sample if self.sampler_kind == SAMPLER_HEUN else euler_sample
        return sampler(sampling_denoiser, x_init, self.sigmas, return_trajectory)

    @torch.no_grad()
    def to_env_units(self, normalized: torch.Tensor) -> np.ndarray:
        """Clip to ``[-1, 1]``, un-normalize and copy to the host (float64)."""
        actions = self.normalizers[ACTION_KEY].unnormalize(
            normalized.clamp(CLIP_MIN, CLIP_MAX)
        )
        return actions.cpu().numpy().astype(np.float64)

    def plan_from_noise(
        self, histories: Sequence[Sequence[dict[str, np.ndarray]]], x_init: torch.Tensor
    ) -> np.ndarray:
        """``PolicyPlan`` for ``B`` histories from given noise: ``(B, T_p, 2)`` env units."""
        return self.to_env_units(self.sample(self.encode(histories), x_init))

    def plan(
        self, history: Sequence[dict[str, np.ndarray]], rng: torch.Generator
    ) -> np.ndarray:
        """``PolicyPlan``: the full ``(T_p, 2)`` plan in env units from ``T_o`` observations.

        Encode, draw one ``T_p x 2`` Gaussian, sample, clip, un-normalize.
        """
        cond = self.encode([history])
        x_init = self.draw_prior(1, rng)
        return self.to_env_units(self.sample(cond, x_init))[0]

    def act(
        self, history: Sequence[dict[str, np.ndarray]], rng: torch.Generator
    ) -> np.ndarray:
        """Return ``T_a`` agent target positions (env units) from ``T_o`` observations."""
        start = self.obs_horizon - 1
        return self.plan(history, rng)[start : start + self.action_horizon]


def build_arm_policy(
    arm: str,
    net: TeacherNet,
    normalizers: dict[str, LinearNormalizer],
    cfg: Config,
    device: torch.device | str,
    student: StudentNet | None = None,
) -> Policy:
    """Policy of one arm of final Table 1 (sampler kind and step count by name)."""
    if arm not in ARM_SAMPLERS:
        raise ValueError(f"Unknown arm '{arm}'; known: {sorted(ARM_SAMPLERS)}")
    sampler_kind, num_steps = ARM_SAMPLERS[arm]
    return Policy(
        net,
        normalizers,
        cfg,
        device,
        num_steps=num_steps,
        sampler_kind=sampler_kind,
        student=student if sampler_kind == SAMPLER_STUDENT else None,
    )
