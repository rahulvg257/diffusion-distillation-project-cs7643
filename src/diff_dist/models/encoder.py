"""Perception encoder E_psi (Alg. 2): ResNet-18 trunk + spatial softmax + linear.

Mirrors robomimic's ``VisualCore`` as used by Diffusion Policy for Push-T images:
random 84x84 crop in training (independent per sample) or center crop in eval,
a randomly initialised torchvision ResNet-18 without avg-pool/fc with BatchNorm
replaced by GroupNorm (16 channels per group), a 1x1 conv to ``K`` keypoint maps,
spatial softmax yielding expected ``(x, y)`` coordinates in ``[-1, 1]``, and a
learned ``Linear(2K -> feature_dim)`` projection.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from diff_dist.config import EncoderConfig


def replace_batchnorm_with_groupnorm(
    module: nn.Module, channels_per_group: int
) -> None:
    """Recursively swap every ``BatchNorm2d`` for ``GroupNorm(C // cpg, C)`` in place."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            num_channels = child.num_features
            if num_channels % channels_per_group != 0:
                raise ValueError(
                    f"{num_channels} channels not divisible by {channels_per_group}"
                )
            setattr(
                module,
                name,
                nn.GroupNorm(num_channels // channels_per_group, num_channels),
            )
        else:
            replace_batchnorm_with_groupnorm(child, channels_per_group)


def resnet18_trunk(channels_per_group: int) -> nn.Sequential:
    """ResNet-18 from random init with the global pool and fc removed."""
    net = torchvision.models.resnet18(weights=None)
    trunk = nn.Sequential(*list(net.children())[:-2])
    replace_batchnorm_with_groupnorm(trunk, channels_per_group)
    return trunk


def random_crop(
    images: torch.Tensor, crop_size: int, rng: torch.Generator | None
) -> torch.Tensor:
    """Crop each image at an independent uniformly random offset (train mode)."""
    batch, _, height, width = images.shape
    max_offset_h = height - crop_size + 1
    max_offset_w = width - crop_size + 1
    offset_h = torch.randint(
        0, max_offset_h, (batch,), generator=rng, device=images.device
    )
    offset_w = torch.randint(
        0, max_offset_w, (batch,), generator=rng, device=images.device
    )
    rows = offset_h[:, None] + torch.arange(crop_size, device=images.device)[None, :]
    cols = offset_w[:, None] + torch.arange(crop_size, device=images.device)[None, :]
    batch_index = torch.arange(batch, device=images.device)[:, None, None]
    # Advanced indexing gathers (B, crop, crop, C); move channels back to axis 1.
    crops = images.permute(0, 2, 3, 1)[batch_index, rows[:, :, None], cols[:, None, :]]
    return crops.permute(0, 3, 1, 2)


def center_crop(images: torch.Tensor, crop_size: int) -> torch.Tensor:
    _, _, height, width = images.shape
    top = (height - crop_size) // 2
    left = (width - crop_size) // 2
    return images[:, :, top : top + crop_size, left : left + crop_size]


class SpatialSoftmax(nn.Module):
    """Expected keypoint coordinates (robomimic ``SpatialSoftmax``, fixed temperature)."""

    def __init__(
        self, in_channels: int, num_keypoints: int, temperature: float
    ) -> None:
        super().__init__()
        self.keypoint_conv = nn.Conv2d(in_channels, num_keypoints, kernel_size=1)
        self.num_keypoints = num_keypoints
        self.temperature = temperature

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = features.shape
        logits = self.keypoint_conv(features).reshape(batch * self.num_keypoints, -1)
        attention = F.softmax(logits / self.temperature, dim=-1)
        ys = torch.linspace(
            -1.0, 1.0, height, device=features.device, dtype=features.dtype
        )
        xs = torch.linspace(
            -1.0, 1.0, width, device=features.device, dtype=features.dtype
        )
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        expected_x = attention @ grid_x.reshape(-1)
        expected_y = attention @ grid_y.reshape(-1)
        keypoints = torch.stack([expected_x, expected_y], dim=-1)
        return keypoints.reshape(batch, self.num_keypoints * 2)


class ImageEncoder(nn.Module):
    """Alg. 2: crop -> ResNet-18 trunk -> spatial softmax -> linear projection."""

    RESNET18_TRUNK_CHANNELS = 512

    def __init__(self, cfg: EncoderConfig, crop_size: int) -> None:
        super().__init__()
        self.crop_size = crop_size
        self.trunk = resnet18_trunk(cfg.group_norm_channels_per_group)
        self.spatial_softmax = SpatialSoftmax(
            self.RESNET18_TRUNK_CHANNELS, cfg.num_keypoints, cfg.softmax_temperature
        )
        self.projection = nn.Linear(cfg.num_keypoints * 2, cfg.feature_dim)
        self.feature_dim = cfg.feature_dim

    def forward(
        self, images: torch.Tensor, train_mode: bool, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        """Encode ``(B, 3, H, W)`` images in ``[-1, 1]`` to ``(B, feature_dim)``."""
        if train_mode:
            if rng is None:
                raise ValueError("train_mode=True requires an explicit crop rng")
            cropped = random_crop(images, self.crop_size, rng)
        else:
            cropped = center_crop(images, self.crop_size)
        return self.projection(self.spatial_softmax(self.trunk(cropped)))
