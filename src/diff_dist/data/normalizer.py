"""Per-dimension min-max normalizer to [-1, 1] (Alg. 1, lines 5-6).

Reproduces Diffusion Policy's ``LinearNormalizer`` in ``limits`` mode:
``x_norm = x * scale + offset`` with ``scale = 2 / (max - min)`` and
``offset = -1 - scale * min``. Dimensions whose range is below ``RANGE_EPS``
get ``scale = 1`` and ``offset = -min`` so a constant input maps to 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

RANGE_EPS = 1.0e-4
OUTPUT_MIN = -1.0
OUTPUT_MAX = 1.0


@dataclass(frozen=True)
class LinearNormalizer:
    """Affine map ``x -> x * scale + offset`` applied along the last axis."""

    scale: np.ndarray
    offset: np.ndarray
    input_min: np.ndarray
    input_max: np.ndarray

    @classmethod
    def fit(cls, data: np.ndarray, range_eps: float = RANGE_EPS) -> "LinearNormalizer":
        """Fit per-dimension limits on ``data`` reshaped to ``(-1, D)``."""
        flat = np.asarray(data, dtype=np.float32).reshape(-1, data.shape[-1])
        if flat.shape[0] == 0:
            raise ValueError("Cannot fit a normalizer on empty data")
        input_min = flat.min(axis=0)
        input_max = flat.max(axis=0)
        input_range = input_max - input_min
        constant = input_range < range_eps
        input_range = np.where(constant, OUTPUT_MAX - OUTPUT_MIN, input_range)
        scale = (OUTPUT_MAX - OUTPUT_MIN) / input_range
        offset = OUTPUT_MIN - scale * input_min
        offset = np.where(constant, (OUTPUT_MAX + OUTPUT_MIN) / 2 - input_min, offset)
        return cls(
            scale=scale.astype(np.float32),
            offset=offset.astype(np.float32),
            input_min=input_min,
            input_max=input_max,
        )

    def normalize(self, x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        if isinstance(x, torch.Tensor):
            scale = torch.as_tensor(self.scale, device=x.device, dtype=x.dtype)
            offset = torch.as_tensor(self.offset, device=x.device, dtype=x.dtype)
            return x * scale + offset
        return np.asarray(x, dtype=np.float32) * self.scale + self.offset

    def unnormalize(self, x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        if isinstance(x, torch.Tensor):
            scale = torch.as_tensor(self.scale, device=x.device, dtype=x.dtype)
            offset = torch.as_tensor(self.offset, device=x.device, dtype=x.dtype)
            return (x - offset) / scale
        return (np.asarray(x, dtype=np.float32) - self.offset) / self.scale

    def to_dict(self) -> dict[str, list[float]]:
        """Plain-list representation safe for ``torch.save(weights_only=True)``."""
        return {
            "scale": self.scale.tolist(),
            "offset": self.offset.tolist(),
            "input_min": self.input_min.tolist(),
            "input_max": self.input_max.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LinearNormalizer":
        return cls(
            scale=np.asarray(data["scale"], dtype=np.float32),
            offset=np.asarray(data["offset"], dtype=np.float32),
            input_min=np.asarray(data["input_min"], dtype=np.float32),
            input_max=np.asarray(data["input_max"], dtype=np.float32),
        )


def normalizers_to_dict(
    normalizers: dict[str, LinearNormalizer],
) -> dict[str, dict[str, list[float]]]:
    return {key: norm.to_dict() for key, norm in normalizers.items()}


def normalizers_from_dict(
    data: dict[str, dict[str, Any]],
) -> dict[str, LinearNormalizer]:
    return {key: LinearNormalizer.from_dict(value) for key, value in data.items()}
