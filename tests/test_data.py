"""Windowing, split, normalizer and image-scaling contracts (Alg. 1)."""

import numpy as np
import pytest
import torch
import zarr

from diff_dist.data.normalizer import LinearNormalizer
from diff_dist.data.pusht_dataset import (
    ACTION_KEY,
    AGENT_POS_KEY,
    PushTWindowDataset,
    ReplayBuffer,
    build_window_indices,
    fit_normalizers,
    load_replay_buffer,
    scale_image_to_unit_range,
    split_episodes,
    window_frame_indices,
)

T_O, T_P, T_A = 2, 16, 8
IMAGE_SIZE = 8


def make_buffer(lengths: list[int], rng: np.random.Generator) -> ReplayBuffer:
    n = sum(lengths)
    return ReplayBuffer(
        img=rng.integers(0, 256, size=(n, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8),
        state=rng.uniform(0, 512, size=(n, 5)).astype(np.float32),
        action=rng.uniform(0, 512, size=(n, 2)).astype(np.float32),
        episode_ends=np.cumsum(lengths).astype(np.int64),
    )


def test_window_count_and_starts_for_episode_of_16():
    windows = build_window_indices(np.array([16]), np.array([0]), T_P, T_O, T_A)
    assert windows.shape == (9, 2)
    assert windows[:, 1].tolist() == list(range(-1, 8))


@pytest.mark.parametrize("length", [1, 5, 7, 8, 16, 100])
def test_window_count_is_max_0_len_minus_7(length):
    windows = build_window_indices(np.array([length]), np.array([0]), T_P, T_O, T_A)
    assert windows.shape[0] == max(0, length - 7)


def test_window_frame_padding_repeats_edges():
    frames = window_frame_indices(
        -1, episode_start=10, episode_length=16, pred_horizon=T_P
    )
    assert frames.tolist() == [10, 10] + list(range(11, 25))
    frames = window_frame_indices(
        7, episode_start=10, episode_length=16, pred_horizon=T_P
    )
    assert frames.tolist() == list(range(17, 26)) + [25] * 7


def test_dataset_item_shapes_and_normalization():
    rng = np.random.default_rng(0)
    buffer = make_buffer([16, 20, 9], rng)
    train_ids = np.array([0, 2])
    normalizers = fit_normalizers(buffer, train_ids)
    dataset = PushTWindowDataset(buffer, train_ids, normalizers, T_O, T_P, T_A)
    assert len(dataset) == 9 + 2
    item = dataset[0]
    assert item["image"].shape == (T_O, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert item["agent_pos"].shape == (T_O, 2)
    assert item["action"].shape == (T_P, 2)
    assert item["image"].min() >= -1.0 and item["image"].max() <= 1.0
    # First window of episode 0 starts at -1: both obs frames are frame 0.
    assert torch.equal(item["image"][0], item["image"][1])
    expected = normalizers[ACTION_KEY].normalize(buffer.action[0:1])
    assert np.allclose(item["action"][0].numpy(), expected[0])
    assert np.allclose(item["action"][1].numpy(), expected[0])


def test_normalizer_fit_uses_training_episodes_only():
    rng = np.random.default_rng(1)
    buffer = make_buffer([10, 10], rng)
    normalizers = fit_normalizers(buffer, np.array([1]))
    assert np.allclose(normalizers[ACTION_KEY].input_min, buffer.action[10:].min(0))
    assert np.allclose(
        normalizers[AGENT_POS_KEY].input_max, buffer.state[10:, :2].max(0)
    )


def test_normalizer_round_trip_and_range():
    rng = np.random.default_rng(2)
    data = rng.uniform(-3, 7, size=(100, 3)).astype(np.float32)
    norm = LinearNormalizer.fit(data)
    normalized = norm.normalize(data)
    assert np.allclose(normalized.min(0), -1.0) and np.allclose(normalized.max(0), 1.0)
    assert np.allclose(norm.unnormalize(normalized), data, atol=1e-5)
    as_tensor = norm.normalize(torch.from_numpy(data))
    assert torch.allclose(as_tensor, torch.from_numpy(normalized))
    assert torch.allclose(
        norm.unnormalize(as_tensor), torch.from_numpy(data), atol=1e-5
    )
    restored = LinearNormalizer.from_dict(norm.to_dict())
    assert np.allclose(restored.normalize(data), normalized)


def test_normalizer_constant_dimension():
    data = np.stack([np.full(50, 3.5), np.linspace(0, 1, 50)], axis=1).astype(
        np.float32
    )
    norm = LinearNormalizer.fit(data)
    assert norm.scale[0] == 1.0
    assert norm.offset[0] == pytest.approx(-3.5)
    assert np.allclose(norm.normalize(data)[:, 0], 0.0)
    assert np.allclose(norm.unnormalize(norm.normalize(data)), data, atol=1e-6)


def test_image_scaling_contract():
    img = np.array([[[[0, 255, 51]]]], dtype=np.uint8)
    scaled = scale_image_to_unit_range(img)
    assert scaled.dtype == np.float32
    assert scaled.ravel().tolist() == pytest.approx([-1.0, 1.0, 2 * 51 / 255 - 1])


def test_split_reproduces_dp_helpers():
    n_episodes, val_fraction, seed = 206, 0.10, 42
    train_ids, val_ids = split_episodes(n_episodes, val_fraction, seed)
    expected_val = np.sort(
        np.random.default_rng(seed).choice(206, size=21, replace=False)
    )
    assert val_ids.tolist() == expected_val.tolist()
    assert len(train_ids) == 185
    assert not set(train_ids) & set(val_ids)
    capped_train, capped_val = split_episodes(
        n_episodes, 0.02, seed, max_train_episodes=90
    )
    assert len(capped_val) == 4 and len(capped_train) == 90
    assert set(capped_train) <= set(range(206)) - set(capped_val)


def test_load_replay_buffer_from_zarr(tmp_path):
    rng = np.random.default_rng(3)
    n = 12
    root = zarr.open_group(str(tmp_path / "store.zarr"), mode="w")
    img = rng.integers(0, 256, size=(n, IMAGE_SIZE, IMAGE_SIZE, 3)).astype(np.float32)
    root.create_array("data/img", data=img)
    root.create_array("data/state", data=rng.uniform(size=(n, 5)).astype(np.float32))
    root.create_array("data/action", data=rng.uniform(size=(n, 2)).astype(np.float32))
    root.create_array("meta/episode_ends", data=np.array([5, 12], dtype=np.int64))
    buffer = load_replay_buffer(tmp_path / "store.zarr")
    assert buffer.img.dtype == np.uint8
    assert np.array_equal(buffer.img, img.astype(np.uint8))
    assert buffer.episode_lengths.tolist() == [5, 7]
    assert buffer.episode_starts.tolist() == [0, 5]
