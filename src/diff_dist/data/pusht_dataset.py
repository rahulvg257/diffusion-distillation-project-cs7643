"""Push-T replay buffer, episode split, normalizer fit and training windows (Alg. 1).

Windowing reproduces Diffusion Policy's ``SequenceSampler`` with
``pad_before = T_o - 1`` and ``pad_after = T_a - 1``: a window ``(e, i)`` covers
episode frames ``i .. i + T_p - 1`` with out-of-range frames replaced by the
episode's first/last frame, so each episode of length ``L_e`` contributes
``max(0, L_e - T_p + T_o + T_a - 1)`` windows. The "current" frame of a window is
``i + T_o - 1`` and the predicted actions include ``T_o - 1`` past actions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import zarr
from torch.utils.data import Dataset

from diff_dist.data.normalizer import LinearNormalizer

logger = logging.getLogger(__name__)

AGENT_POS_DIMS = slice(0, 2)
IMAGE_MAX_VALUE = 255.0
ACTION_KEY = "action"
AGENT_POS_KEY = "agent_pos"


@dataclass(frozen=True)
class ReplayBuffer:
    """In-memory copy of the replay buffer arrays."""

    img: np.ndarray  # (N, H, W, 3) uint8
    state: np.ndarray  # (N, 5) float32
    action: np.ndarray  # (N, 2) float32
    episode_ends: np.ndarray  # (E,) int64, exclusive end frame of each episode

    @property
    def n_episodes(self) -> int:
        return int(self.episode_ends.shape[0])

    @property
    def episode_starts(self) -> np.ndarray:
        return np.concatenate([[0], self.episode_ends[:-1]]).astype(np.int64)

    @property
    def episode_lengths(self) -> np.ndarray:
        return self.episode_ends - self.episode_starts

    @property
    def agent_pos(self) -> np.ndarray:
        return self.state[:, AGENT_POS_DIMS]


def load_replay_buffer(zarr_path: str | Path) -> ReplayBuffer:
    """Load ``data/img``, ``data/state``, ``data/action`` and ``meta/episode_ends``.

    The released store keeps images as float32 holding integral values in
    ``[0, 255]``; they are converted to uint8 losslessly (checked) to keep the
    in-memory footprint at ~0.7 GB.
    """
    root = zarr.open(str(zarr_path), mode="r")
    img = root["data/img"][:]
    if img.dtype != np.uint8:
        if (
            img.min() < 0
            or img.max() > IMAGE_MAX_VALUE
            or not np.all(img == np.round(img))
        ):
            raise ValueError(
                "data/img is not integral in [0, 255]; refusing uint8 cast"
            )
        img = img.astype(np.uint8)
    state = np.asarray(root["data/state"][:], dtype=np.float32)
    action = np.asarray(root["data/action"][:], dtype=np.float32)
    episode_ends = np.asarray(root["meta/episode_ends"][:], dtype=np.int64)
    if episode_ends[-1] != img.shape[0]:
        raise ValueError(
            f"episode_ends[-1]={episode_ends[-1]} does not match {img.shape[0]} frames"
        )
    logger.info(
        "Loaded replay buffer: %d frames, %d episodes, img %s",
        img.shape[0],
        episode_ends.shape[0],
        img.shape[1:],
    )
    return ReplayBuffer(img=img, state=state, action=action, episode_ends=episode_ends)


def check_image_size(buffer: ReplayBuffer, image_size: int) -> None:
    """Fail loudly if the stored frames do not match ``data.image_size``."""
    height, width = buffer.img.shape[1:3]
    if (height, width) != (image_size, image_size):
        raise ValueError(
            f"Replay buffer frames are {height}x{width}; config expects "
            f"{image_size}x{image_size}"
        )


def split_episodes(
    n_episodes: int,
    val_fraction: float,
    seed: int,
    max_train_episodes: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted ``(train_ids, val_ids)`` reproducing DP's split helpers.

    Validation: ``n_val = min(max(1, round(f * E)), E - 1)`` episodes chosen by
    ``default_rng(seed).choice`` without replacement (``get_val_mask``). Training:
    the complement, optionally subsampled to ``max_train_episodes`` with a fresh
    ``default_rng(seed)`` (``downsample_mask``).
    """
    if val_fraction <= 0:
        val_ids = np.zeros(0, dtype=np.int64)
    else:
        n_val = min(max(1, round(n_episodes * val_fraction)), n_episodes - 1)
        rng = np.random.default_rng(seed=seed)
        val_ids = rng.choice(n_episodes, size=n_val, replace=False)
    val_mask = np.zeros(n_episodes, dtype=bool)
    val_mask[val_ids] = True
    train_ids = np.nonzero(~val_mask)[0]
    if max_train_episodes is not None and train_ids.shape[0] > max_train_episodes:
        rng = np.random.default_rng(seed=seed)
        keep = rng.choice(
            train_ids.shape[0], size=int(max_train_episodes), replace=False
        )
        train_ids = train_ids[keep]
    return np.sort(train_ids).astype(np.int64), np.sort(val_ids).astype(np.int64)


def build_window_indices(
    episode_lengths: np.ndarray,
    episode_ids: np.ndarray,
    pred_horizon: int,
    obs_horizon: int,
    action_horizon: int,
) -> np.ndarray:
    """Return an ``(W, 2)`` int64 array of ``(episode_id, start_frame)`` windows.

    ``start_frame`` is relative to the episode and ranges over
    ``-pad_before .. L_e - T_p + pad_after`` inclusive, with
    ``pad_before = T_o - 1`` and ``pad_after = T_a - 1``.
    """
    pad_before = obs_horizon - 1
    pad_after = action_horizon - 1
    windows: list[np.ndarray] = []
    for episode in episode_ids:
        length = int(episode_lengths[episode])
        starts = np.arange(-pad_before, length - pred_horizon + pad_after + 1)
        if starts.shape[0] == 0:
            continue
        windows.append(np.stack([np.full_like(starts, episode), starts], axis=1))
    if not windows:
        return np.zeros((0, 2), dtype=np.int64)
    return np.concatenate(windows, axis=0).astype(np.int64)


def window_frame_indices(
    start: int, episode_start: int, episode_length: int, pred_horizon: int
) -> np.ndarray:
    """Absolute frame indices of a window; out-of-range offsets repeat edge frames."""
    offsets = np.clip(start + np.arange(pred_horizon), 0, episode_length - 1)
    return offsets + episode_start


def fit_normalizers(
    buffer: ReplayBuffer, train_episode_ids: np.ndarray
) -> dict[str, LinearNormalizer]:
    """Fit action and agent-position normalizers on training episodes only."""
    starts = buffer.episode_starts
    ends = buffer.episode_ends
    frame_mask = np.zeros(buffer.action.shape[0], dtype=bool)
    for episode in train_episode_ids:
        frame_mask[starts[episode] : ends[episode]] = True
    return {
        ACTION_KEY: LinearNormalizer.fit(buffer.action[frame_mask]),
        AGENT_POS_KEY: LinearNormalizer.fit(buffer.agent_pos[frame_mask]),
    }


def scale_image_to_unit_range(img_uint8: np.ndarray) -> np.ndarray:
    """Map ``{0..255}`` images to ``[-1, 1]`` as ``2 * img / 255 - 1`` (float32)."""
    return (2.0 / IMAGE_MAX_VALUE) * img_uint8.astype(np.float32) - 1.0


class PushTWindowDataset(Dataset):
    """Training windows materialized on access (Alg. 1, lines 13-14).

    Each item is a dict with
    ``image`` ``(T_o, 3, H, W)`` float32 in ``[-1, 1]``,
    ``agent_pos`` ``(T_o, 2)`` normalized, and
    ``action`` ``(T_p, 2)`` normalized.
    """

    def __init__(
        self,
        buffer: ReplayBuffer,
        episode_ids: np.ndarray,
        normalizers: dict[str, LinearNormalizer],
        obs_horizon: int,
        pred_horizon: int,
        action_horizon: int,
    ) -> None:
        self.buffer = buffer
        self.normalizers = normalizers
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.windows = build_window_indices(
            buffer.episode_lengths,
            episode_ids,
            pred_horizon,
            obs_horizon,
            action_horizon,
        )
        self._starts = buffer.episode_starts
        self._lengths = buffer.episode_lengths

    def __len__(self) -> int:
        return int(self.windows.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        episode, start = self.windows[index]
        frames = window_frame_indices(
            int(start),
            int(self._starts[episode]),
            int(self._lengths[episode]),
            self.pred_horizon,
        )
        obs_frames = frames[: self.obs_horizon]
        image = scale_image_to_unit_range(self.buffer.img[obs_frames])
        image = np.moveaxis(image, -1, 1)  # (T_o, 3, H, W)
        agent_pos = self.normalizers[AGENT_POS_KEY].normalize(
            self.buffer.agent_pos[obs_frames]
        )
        action = self.normalizers[ACTION_KEY].normalize(self.buffer.action[frames])
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)),
            "agent_pos": torch.from_numpy(agent_pos),
            "action": torch.from_numpy(action),
        }
