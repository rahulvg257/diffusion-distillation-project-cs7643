"""FiLM-conditioned 1-D U-Net F_theta (Alg. 3): Diffusion Policy's ``ConditionalUnet1D``.

Global conditioning only (``obs_as_global_cond=True``, ``cond_predict_scale=True``),
with the sinusoidal timestep embedding fed the real-valued EDM noise coordinate
``c_noise(sigma)`` instead of an integer DDPM step. Tensors are channel-first,
``(B, C, T)``. The shallowest skip connection is pushed but never popped, as in the
reference implementation, so published checkpoints and parameter counts match.

Final-stage extension (final Alg. 1, ``StudentUNet``): with
``stop_level_input=True`` the global conditioning also carries the embedding of a
second (stop) noise coordinate, produced by the *same* noise MLP, so every FiLM
layer takes ``2 * noise_embed_dim + global_cond_dim`` inputs. Every residual block
accepts an explicit dropout rate and a generator for its masks. The default
arguments (no stop level, rate 0) build and evaluate the teacher's module
unchanged.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from diff_dist.config import UNetConfig

SINUSOIDAL_MAX_PERIOD = 10000.0
NOISE_MLP_WIDTH_FACTOR = 4
NO_DROPOUT = 0.0


def generator_dropout(
    x: torch.Tensor, rate: float, rng: torch.Generator | None
) -> torch.Tensor:
    """Element-wise dropout with masks drawn from ``rng`` (final Sec. 3.3).

    Each element is kept with probability ``1 - rate`` and the result is rescaled
    by ``1 / (1 - rate)``. The mask depends only on the explicit generator, never
    on the module's train/eval mode; ``rate == 0`` returns ``x`` untouched and
    draws nothing.
    """
    if rate == NO_DROPOUT:
        return x
    if not 0.0 < rate < 1.0:
        raise ValueError(f"Dropout rate must lie in [0, 1), got {rate}")
    if rng is None:
        raise ValueError("A dropout rate > 0 requires an explicit mask generator")
    keep = torch.rand(x.shape, generator=rng, device=x.device, dtype=x.dtype) >= rate
    return x * keep.to(x.dtype) / (1.0 - rate)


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

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        dropout_rate: float = NO_DROPOUT,
        dropout_rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Final Alg. 1, line 4: dropout after the first conv block (before FiLM)
        and on the block output (after the residual sum); none at rate 0."""
        h = self.conv_in(x)
        h = generator_dropout(h, dropout_rate, dropout_rng)
        scale, bias = (
            self.film(cond).reshape(cond.shape[0], 2, self.out_ch, 1).unbind(1)
        )
        h = scale * h + bias
        h = self.conv_out(h)
        return generator_dropout(h + self.residual(x), dropout_rate, dropout_rng)


class UNet1D(nn.Module):
    """Raw denoising network ``F(x, c_noise, global_cond) -> (B, C, T)``."""

    def __init__(
        self,
        cfg: UNetConfig,
        input_dim: int,
        global_cond_dim: int,
        stop_level_input: bool = False,
    ) -> None:
        super().__init__()
        dims = [input_dim, *cfg.down_dims]
        embed_dim = cfg.noise_embed_dim
        self.stop_level_input = stop_level_input
        self.noise_embed_dim = embed_dim
        self.noise_encoder = nn.Sequential(
            SinusoidalEmbedding(embed_dim),
            nn.Linear(embed_dim, embed_dim * NOISE_MLP_WIDTH_FACTOR),
            nn.Mish(),
            nn.Linear(embed_dim * NOISE_MLP_WIDTH_FACTOR, embed_dim),
        )
        # Final Alg. 1, line 2: [e | e' | c] for the student, [e | c] for the teacher.
        n_noise_embeddings = 2 if stop_level_input else 1
        cond_dim = n_noise_embeddings * embed_dim + global_cond_dim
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

    @property
    def last_layer_weight(self) -> nn.Parameter:
        """Weight of the final 1x1 convolution (``phi_L`` of final Eq. 3)."""
        return self.final_conv[-1].weight

    def forward(
        self,
        x: torch.Tensor,
        c_noise: torch.Tensor,
        global_cond: torch.Tensor,
        c_noise_stop: torch.Tensor | None = None,
        dropout_rate: float = NO_DROPOUT,
        dropout_rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        """``x``: ``(B, C, T)``; ``c_noise``: ``(B,)``; ``global_cond``: ``(B, G)``.

        ``c_noise_stop`` ``(B,)`` is the stop noise coordinate of final Alg. 1 and
        is required exactly when the network was built with
        ``stop_level_input=True``. ``dropout_rate`` is handed to every residual
        block (down, middle and up) together with ``dropout_rng``.
        """
        if self.stop_level_input:
            if c_noise_stop is None:
                raise ValueError("This network needs the stop noise coordinate")
            cond = torch.cat(
                [
                    self.noise_encoder(c_noise),
                    self.noise_encoder(c_noise_stop),
                    global_cond,
                ],
                dim=-1,
            )
        else:
            if c_noise_stop is not None:
                raise ValueError("This network has no stop-level input")
            cond = torch.cat([self.noise_encoder(c_noise), global_cond], dim=-1)
        skips: list[torch.Tensor] = []
        h = x
        for block_a, block_b, downsample in self.down_modules:
            h = block_a(h, cond, dropout_rate, dropout_rng)
            h = block_b(h, cond, dropout_rate, dropout_rng)
            skips.append(h)
            h = downsample(h)
        for block in self.mid_modules:
            h = block(h, cond, dropout_rate, dropout_rng)
        for block_a, block_b, upsample in self.up_modules:
            h = torch.cat([h, skips.pop()], dim=1)
            h = block_a(h, cond, dropout_rate, dropout_rng)
            h = block_b(h, cond, dropout_rate, dropout_rng)
            h = upsample(h)
        return self.final_conv(h)
