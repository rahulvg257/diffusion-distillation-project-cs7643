"""FiLM-conditioned 1-D U-Net F_theta (Alg. 3): Diffusion Policy's ``ConditionalUnet1D``.

Global conditioning only (``obs_as_global_cond=True``, ``cond_predict_scale=True``),
with the sinusoidal timestep embedding fed the real-valued EDM noise coordinate
``c_noise(sigma)`` instead of an integer DDPM step. Tensors are channel-first,
``(B, C, T)``. The shallowest skip connection is pushed but never popped, as in the
reference implementation, so published checkpoints and parameter counts match.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from diff_dist.config import UNetConfig

SINUSOIDAL_MAX_PERIOD = 10000.0
NOISE_MLP_WIDTH_FACTOR = 4


class SinusoidalEmbedding(nn.Module):
    """Standard sin/cos embedding of a real scalar into ``dim`` features."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(SINUSOIDAL_MAX_PERIOD)
            * torch.arange(half, device=value.device, dtype=value.dtype)
            / (half - 1)
        )
        angles = value[:, None] * freqs[None, :]
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


class Conv1dBlock(nn.Module):
    """Conv1d -> GroupNorm -> Mish."""

    def __init__(
        self, in_ch: int, out_ch: int, kernel_size: int, n_groups: int
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_ch),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    """Two conv blocks with FiLM (scale, bias) from the global conditioning vector."""

    def __init__(
        self, in_ch: int, out_ch: int, cond_dim: int, kernel_size: int, n_groups: int
    ) -> None:
        super().__init__()
        self.conv_in = Conv1dBlock(in_ch, out_ch, kernel_size, n_groups)
        self.conv_out = Conv1dBlock(out_ch, out_ch, kernel_size, n_groups)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, out_ch * 2))
        self.out_ch = out_ch
        self.residual = (
            nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        scale, bias = (
            self.film(cond).reshape(cond.shape[0], 2, self.out_ch, 1).unbind(1)
        )
        h = scale * h + bias
        h = self.conv_out(h)
        return h + self.residual(x)


class UNet1D(nn.Module):
    """Raw denoising network ``F(x, c_noise, global_cond) -> (B, C, T)``."""

    def __init__(self, cfg: UNetConfig, input_dim: int, global_cond_dim: int) -> None:
        super().__init__()
        dims = [input_dim, *cfg.down_dims]
        embed_dim = cfg.noise_embed_dim
        self.noise_encoder = nn.Sequential(
            SinusoidalEmbedding(embed_dim),
            nn.Linear(embed_dim, embed_dim * NOISE_MLP_WIDTH_FACTOR),
            nn.Mish(),
            nn.Linear(embed_dim * NOISE_MLP_WIDTH_FACTOR, embed_dim),
        )
        cond_dim = embed_dim + global_cond_dim
        in_out = list(zip(dims[:-1], dims[1:]))
        k, g = cfg.kernel_size, cfg.n_groups

        self.down_modules = nn.ModuleList()
        for level, (dim_in, dim_out) in enumerate(in_out):
            is_last = level == len(in_out) - 1
            self.down_modules.append(
                nn.ModuleList(
                    [
                        ConditionalResidualBlock1D(dim_in, dim_out, cond_dim, k, g),
                        ConditionalResidualBlock1D(dim_out, dim_out, cond_dim, k, g),
                        (
                            nn.Identity()
                            if is_last
                            else nn.Conv1d(dim_out, dim_out, 3, 2, 1)
                        ),
                    ]
                )
            )

        mid_dim = dims[-1]
        self.mid_modules = nn.ModuleList(
            [
                ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, k, g),
                ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, k, g),
            ]
        )

        self.up_modules = nn.ModuleList()
        for level, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = level == len(in_out) - 1
            self.up_modules.append(
                nn.ModuleList(
                    [
                        ConditionalResidualBlock1D(dim_out * 2, dim_in, cond_dim, k, g),
                        ConditionalResidualBlock1D(dim_in, dim_in, cond_dim, k, g),
                        (
                            nn.Identity()
                            if is_last
                            else nn.ConvTranspose1d(dim_in, dim_in, 4, 2, 1)
                        ),
                    ]
                )
            )

        start_dim = cfg.down_dims[0]
        self.final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, k, g), nn.Conv1d(start_dim, input_dim, 1)
        )

    def forward(
        self, x: torch.Tensor, c_noise: torch.Tensor, global_cond: torch.Tensor
    ) -> torch.Tensor:
        """``x``: ``(B, C, T)``; ``c_noise``: ``(B,)``; ``global_cond``: ``(B, G)``."""
        cond = torch.cat([self.noise_encoder(c_noise), global_cond], dim=-1)
        skips: list[torch.Tensor] = []
        h = x
        for block_a, block_b, downsample in self.down_modules:
            h = block_a(h, cond)
            h = block_b(h, cond)
            skips.append(h)
            h = downsample(h)
        for block in self.mid_modules:
            h = block(h, cond)
        for block_a, block_b, upsample in self.up_modules:
            h = torch.cat([h, skips.pop()], dim=1)
            h = block_a(h, cond)
            h = block_b(h, cond)
            h = upsample(h)
        return self.final_conv(h)
