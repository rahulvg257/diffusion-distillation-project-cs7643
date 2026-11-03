"""U-Net shapes, FiLM sensitivity and the perception encoder."""

import pytest
import torch

from diff_dist.config import PUBLISHED_UNET_WIDTHS, EncoderConfig, UNetConfig
from diff_dist.models.encoder import ImageEncoder, center_crop, random_crop
from diff_dist.models.unet1d import UNet1D
from diff_dist.policy import ACTION_DIM

TINY_WIDTHS = (8, 16, 32)
COND_DIM = 132
T_P = 16


def tiny_unet() -> UNet1D:
    torch.manual_seed(0)
    return UNet1D(UNetConfig(down_dims=TINY_WIDTHS), ACTION_DIM, COND_DIM)


def test_unet_output_shape_and_internal_lengths():
    net = tiny_unet()
    lengths: list[int] = []

    def record(module, inputs, output):
        lengths.append(output.shape[-1])

    for _, _, downsample in net.down_modules:
        downsample.register_forward_hook(record)
    net.mid_modules[-1].register_forward_hook(record)
    for _, _, upsample in net.up_modules:
        upsample.register_forward_hook(record)

    x = torch.randn(2, ACTION_DIM, T_P)
    out = net(x, torch.zeros(2), torch.randn(2, COND_DIM))
    assert out.shape == (2, ACTION_DIM, T_P)
    # down: 16->8, 8->4, (identity at the last level) 4; mid: 4; up: 4->8, 8->16.
    assert lengths == [8, 4, 4, 4, 8, 16]


def test_unet_is_sensitive_to_conditioning_and_noise_level():
    net = tiny_unet()
    x = torch.randn(1, ACTION_DIM, T_P)
    cond_a = torch.randn(1, COND_DIM)
    cond_b = torch.randn(1, COND_DIM)
    out_a = net(x, torch.zeros(1), cond_a)
    out_b = net(x, torch.zeros(1), cond_b)
    out_c = net(x, torch.ones(1), cond_a)
    assert not torch.allclose(out_a, out_b)
    assert not torch.allclose(out_a, out_c)
    assert torch.allclose(out_a, net(x, torch.zeros(1), cond_a))


def test_film_modulates_each_channel():
    net = tiny_unet()
    block = net.down_modules[0][0]
    h = torch.randn(1, ACTION_DIM, T_P)
    cond = torch.zeros(1, net.noise_encoder[-1].out_features + COND_DIM)
    base = block(h, cond)
    with torch.no_grad():
        block.film[-1].bias[: block.out_ch] += 1.0  # scale shift for every channel
    assert not torch.allclose(block(h, cond), base)


def test_published_widths_construct_with_expected_parameter_count():
    net = UNet1D(UNetConfig(down_dims=PUBLISHED_UNET_WIDTHS), ACTION_DIM, COND_DIM)
    n_params = sum(p.numel() for p in net.parameters())
    assert 2.0e8 < n_params < 3.0e8


def test_random_crop_offsets_are_independent_and_in_range():
    images = torch.arange(2 * 3 * 96 * 96, dtype=torch.float32).reshape(2, 3, 96, 96)
    rng = torch.Generator().manual_seed(0)
    crops = random_crop(images, 84, rng)
    assert crops.shape == (2, 3, 84, 84)
    for b in range(2):
        top_left = crops[b, 0, 0, 0].item()
        flat = int(top_left) - b * 3 * 96 * 96
        row, col = divmod(flat, 96)
        assert 0 <= row <= 12 and 0 <= col <= 12
        assert torch.equal(crops[b], images[b, :, row : row + 84, col : col + 84])
    assert torch.equal(center_crop(images, 84), images[:, :, 6:90, 6:90])


def test_encoder_output_and_group_norm():
    torch.manual_seed(0)
    encoder = ImageEncoder(EncoderConfig(), crop_size=84)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in encoder.modules())
    assert any(isinstance(m, torch.nn.GroupNorm) for m in encoder.modules())
    images = torch.rand(4, 3, 96, 96) * 2 - 1
    with torch.no_grad():
        trunk_out = encoder.trunk(center_crop(images, 84))
        assert trunk_out.shape == (4, 512, 3, 3)
        keypoints = encoder.spatial_softmax(trunk_out)
        assert keypoints.shape == (4, 64)
        assert keypoints.abs().max() <= 1.0
        feats = encoder(images, train_mode=False)
        assert feats.shape == (4, 64)
        train_feats = encoder(
            images, train_mode=True, rng=torch.Generator().manual_seed(1)
        )
        assert train_feats.shape == (4, 64)
    with pytest.raises(ValueError):
        encoder(images, train_mode=True, rng=None)
