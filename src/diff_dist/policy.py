"""Teacher network container and the planning call PolicyAct (Alg. 6)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from diff_dist.config import Config
from diff_dist.data.normalizer import LinearNormalizer
from diff_dist.data.pusht_dataset import ACTION_KEY, AGENT_POS_KEY
from diff_dist.models.edm import (
    CLIP_MAX,
    CLIP_MIN,
    EDMDenoiser,
    clipped,
    heun_sample,
    karras_sigmas,
    sample_prior,
)
from diff_dist.models.encoder import ImageEncoder
from diff_dist.models.unet1d import UNet1D

ACTION_DIM = 2
AGENT_POS_DIM = 2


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


def scale_env_image(image: torch.Tensor) -> torch.Tensor:
    """Env images arrive in ``[0, 1]``; training used ``2 * img / 255 - 1``."""
    return 2.0 * image - 1.0


class Policy:
    """Alg. 6: encode the observation history, Heun-sample, un-normalize, slice."""

    def __init__(
        self,
        net: TeacherNet,
        normalizers: dict[str, LinearNormalizer],
        cfg: Config,
        device: torch.device | str,
        num_steps: int | None = None,
        clip_denoised: bool | None = None,
    ) -> None:
        self.net = net.to(device).eval()
        self.normalizers = normalizers
        self.cfg = cfg
        self.device = torch.device(device)
        self.num_steps = cfg.sampler.num_steps if num_steps is None else num_steps
        self.clip_denoised = (
            cfg.sampler.clip_denoised if clip_denoised is None else clip_denoised
        )
        self.sigmas = karras_sigmas(self.num_steps, cfg.edm)
        self.obs_horizon = cfg.data.obs_horizon
        self.pred_horizon = cfg.data.pred_horizon
        self.action_horizon = cfg.data.action_horizon

    @torch.no_grad()
    def act(
        self, history: Sequence[dict[str, np.ndarray]], rng: torch.Generator
    ) -> np.ndarray:
        """Return ``T_a`` agent target positions (env units) from ``T_o`` observations."""
        if len(history) != self.obs_horizon:
            raise ValueError(
                f"Expected {self.obs_horizon} observations, got {len(history)}"
            )
        images = torch.from_numpy(np.stack([obs["image"] for obs in history])).to(
            self.device
        )
        agent_pos = torch.from_numpy(
            np.stack([obs["agent_pos"] for obs in history]).astype(np.float32)
        ).to(self.device)
        images = scale_env_image(images)[None]
        agent_pos = self.normalizers[AGENT_POS_KEY].normalize(agent_pos)[None]
        cond = self.net.conditioning(images, agent_pos, train_mode=False)

        def denoise(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
            return self.net.denoiser(x, sigma, cond)

        sampling_denoiser = clipped(denoise) if self.clip_denoised else denoise
        x_init = sample_prior(
            (1, self.pred_horizon, ACTION_DIM), self.cfg.edm.sigma_max, rng, self.device
        )
        actions = heun_sample(sampling_denoiser, x_init, self.sigmas)
        actions = self.normalizers[ACTION_KEY].unnormalize(
            actions.clamp(CLIP_MIN, CLIP_MAX)
        )
        start = self.obs_horizon - 1
        executed = actions[0, start : start + self.action_horizon]
        return executed.cpu().numpy().astype(np.float64)
