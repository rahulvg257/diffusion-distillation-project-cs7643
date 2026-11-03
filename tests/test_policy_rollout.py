"""Policy planning call, rollout loop, evaluation summary, config and checkpoints."""

import numpy as np
import pytest
import torch

from diff_dist.checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    load_checkpoint,
    policy_from_checkpoint,
    save_checkpoint,
)
from diff_dist.config import Config, UNetConfig, from_dict, load_config, to_dict
from diff_dist.data.normalizer import LinearNormalizer, normalizers_to_dict
from diff_dist.data.pusht_dataset import ACTION_KEY, AGENT_POS_KEY
from diff_dist.envs.pusht import PushTImageEnv
from diff_dist.evaluate import bootstrap_ci, seed_list, summarize
from diff_dist.policy import Policy, TeacherNet
from diff_dist.rollout import EpisodeRecord, rollout_episode

TINY_WIDTHS = (8, 16, 32)


def tiny_config() -> Config:
    cfg = Config()
    cfg.unet = UNetConfig(down_dims=TINY_WIDTHS)
    cfg.sampler.num_steps = 2
    return cfg


def env_normalizers() -> dict[str, LinearNormalizer]:
    span = np.array([[0.0, 0.0], [512.0, 512.0]], dtype=np.float32)
    return {
        ACTION_KEY: LinearNormalizer.fit(span),
        AGENT_POS_KEY: LinearNormalizer.fit(span),
    }


def fake_obs(rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {
        "image": rng.random((3, 96, 96), dtype=np.float32),
        "agent_pos": rng.uniform(0, 512, size=2),
    }


class FixedDenoiser(torch.nn.Module):
    """Stands in for ``TeacherNet.denoiser``; ignores the conditioning vector."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, sigma, global_cond):
        return self.fn(x, sigma)


def policy_with_denoiser(fn, cfg: Config, clip_denoised: bool | None = None) -> Policy:
    torch.manual_seed(0)
    net = TeacherNet(cfg)
    net.denoiser = FixedDenoiser(fn)
    return Policy(net, env_normalizers(), cfg, "cpu", clip_denoised=clip_denoised)


def test_policy_act_executes_indices_1_to_8_of_the_denoised_sequence():
    cfg = tiny_config()
    t_p, t_a = cfg.data.pred_horizon, cfg.data.action_horizon
    # Denoised action at time index k is k / T_p in both coordinates; with a
    # constant denoiser the final Euler step returns it exactly.
    sequence = (torch.arange(t_p, dtype=torch.float32) / t_p)[None, :, None].expand(
        1, t_p, 2
    )
    policy = policy_with_denoiser(lambda x, sigma: sequence.clone(), cfg)
    rng = np.random.default_rng(0)
    plan = policy.act([fake_obs(rng), fake_obs(rng)], torch.Generator().manual_seed(0))
    expected = env_normalizers()[ACTION_KEY].unnormalize(sequence[0].numpy())
    assert plan.shape == (t_a, 2)
    assert np.allclose(plan, expected[1 : 1 + t_a], rtol=0, atol=1e-4)
    assert not np.allclose(plan, expected[0:t_a], rtol=0, atol=1e-4)


def test_policy_act_clips_denoiser_at_every_evaluation():
    from diff_dist.models.edm import clipped, heun_sample, karras_sigmas, sample_prior
    from test_edm import out_of_range_denoiser

    cfg = tiny_config()
    # Spec default N; with N=2 both paths overshoot the final clip and coincide.
    cfg.sampler.num_steps = 18
    shape = (1, cfg.data.pred_horizon, 2)
    sigmas = karras_sigmas(cfg.sampler.num_steps, cfg.edm)
    x_init = sample_prior(
        shape, cfg.edm.sigma_max, torch.Generator().manual_seed(3), "cpu"
    )
    clipped_ref = heun_sample(clipped(out_of_range_denoiser), x_init, sigmas)
    unclipped_ref = heun_sample(out_of_range_denoiser, x_init, sigmas)
    assert not torch.allclose(clipped_ref, unclipped_ref)
    norm = env_normalizers()[ACTION_KEY]
    rng = np.random.default_rng(0)
    history = [fake_obs(rng), fake_obs(rng)]
    start = cfg.data.obs_horizon - 1
    end = start + cfg.data.action_horizon

    plan_clipped = policy_with_denoiser(
        out_of_range_denoiser, cfg, clip_denoised=True
    ).act(history, torch.Generator().manual_seed(3))
    expected = norm.unnormalize(clipped_ref.clamp(-1, 1)[0, start:end].numpy())
    assert np.allclose(plan_clipped, expected, rtol=0, atol=1e-4)

    plan_unclipped = policy_with_denoiser(
        out_of_range_denoiser, cfg, clip_denoised=False
    ).act(history, torch.Generator().manual_seed(3))
    expected_unclipped = norm.unnormalize(
        unclipped_ref.clamp(-1, 1)[0, start:end].numpy()
    )
    assert np.allclose(plan_unclipped, expected_unclipped, rtol=0, atol=1e-4)
    assert not np.allclose(plan_clipped, plan_unclipped, rtol=0, atol=1e-4)


def test_training_and_inference_image_preprocessing_agree():
    from diff_dist.data.pusht_dataset import scale_image_to_unit_range
    from diff_dist.policy import scale_env_image

    rng = np.random.default_rng(0)
    raw = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    # Training path (dataset helper): uint8 HWC -> [-1, 1] CHW.
    train_image = torch.from_numpy(np.moveaxis(scale_image_to_unit_range(raw), -1, 0))
    # Inference path: the env returns float32 CHW in [0, 1]; Policy.act applies 2I-1.
    env_obs = np.moveaxis(raw.astype(np.float32) / 255, -1, 0)
    infer_image = scale_env_image(torch.from_numpy(env_obs))
    assert torch.allclose(train_image, infer_image, rtol=0, atol=1e-6)
    torch.manual_seed(0)
    net = TeacherNet(tiny_config()).eval()
    pos = torch.zeros(1, 2, 2)
    with torch.no_grad():
        cond_train = net.conditioning(
            train_image[None, None].expand(1, 2, 3, 96, 96), pos, False
        )
        cond_infer = net.conditioning(
            infer_image[None, None].expand(1, 2, 3, 96, 96), pos, False
        )
    assert torch.allclose(cond_train, cond_infer, rtol=0, atol=1e-5)


def test_policy_act_is_deterministic_given_noise_seed():
    torch.manual_seed(0)
    cfg = tiny_config()
    policy = Policy(TeacherNet(cfg), env_normalizers(), cfg, "cpu")
    rng = np.random.default_rng(0)
    history = [fake_obs(rng), fake_obs(rng)]
    plan_a = policy.act(history, torch.Generator().manual_seed(5))
    plan_b = policy.act(history, torch.Generator().manual_seed(5))
    plan_c = policy.act(history, torch.Generator().manual_seed(6))
    assert plan_a.shape == (cfg.data.action_horizon, 2)
    assert np.array_equal(plan_a, plan_b)
    assert not np.array_equal(plan_a, plan_c)
    assert plan_a.min() >= 0.0 and plan_a.max() <= 512.0
    with pytest.raises(ValueError):
        policy.act(history[:1], torch.Generator().manual_seed(0))


def test_rollout_with_scripted_policy_and_state_entry_point():
    env = PushTImageEnv(legacy=True)
    calls: list[int] = []

    def push_toward_goal(history, rng):
        calls.append(len(history))
        block = env.get_state().pose[2:4]
        return np.tile(block, (8, 1))

    record = rollout_episode(
        env,
        push_toward_goal,
        obs_horizon=2,
        max_steps=20,
        success_threshold=0.95,
        rng=torch.Generator().manual_seed(0),
        seed=100000,
    )
    assert isinstance(record, EpisodeRecord)
    assert record.n_steps == 20 and len(record.trace) == 20
    assert all(n == 2 for n in calls)
    assert record.trace[-1][0] == 20
    assert record.success == (record.max_coverage > 0.95)
    assert 0.0 <= record.final_coverage <= 1.0

    # Entry point for the perturbation study: external state and history.
    state = env.get_state()
    history = [env.set_state_exact(state)[0]] * 2
    record_state = rollout_episode(
        env,
        push_toward_goal,
        obs_horizon=2,
        max_steps=8,
        success_threshold=0.95,
        rng=torch.Generator().manual_seed(0),
        init_state=state,
        init_history=history,
    )
    assert record_state.seed is None and len(record_state.init_state) == 5
    assert record_state.n_steps == 8
    with pytest.raises(ValueError):
        rollout_episode(
            env,
            push_toward_goal,
            2,
            8,
            0.95,
            torch.Generator(),
            seed=1,
            init_state=state,
        )
    env.close()


def test_rollout_stops_on_termination():
    # Non-legacy reset places the block pose exactly, so the goal pose is solved.
    env = PushTImageEnv(legacy=False)
    env.reset_to_state = np.array([100.0, 100.0, 256.0, 256.0, np.pi / 4])

    def stay(history, rng):
        return np.tile(np.array([100.0, 100.0]), (8, 1))

    record = rollout_episode(
        env, stay, 2, 300, 0.95, torch.Generator().manual_seed(0), seed=1
    )
    assert record.success and record.success_step == 1 and record.n_steps == 1
    env.close()


def test_summary_and_bootstrap():
    records = [
        EpisodeRecord(
            seed=i,
            init_state=None,
            success=i % 2 == 0,
            max_coverage=0.5 + 0.1 * i,
            max_reward=0.6 + 0.1 * i,
            final_coverage=0.4,
            success_step=10 * i if i % 2 == 0 else None,
            n_steps=100,
            trace=[],
        )
        for i in range(4)
    ]
    summary = summarize(records, bootstrap_samples=200, bootstrap_seed=0)
    assert summary["n_episodes"] == 4 and summary["n_success"] == 2
    assert summary["success_rate"] == 0.5
    assert summary["mean_max_reward"] == pytest.approx(0.75)
    assert summary["mean_max_coverage"] == pytest.approx(0.65)
    assert summary["mean_final_coverage"] == pytest.approx(0.4)
    assert summary["median_success_step"] == 10.0
    lo, hi = summary["success_rate_ci95"]
    assert 0.0 <= lo <= 0.5 <= hi <= 1.0
    values = np.array([1.0, 1.0, 1.0])
    assert bootstrap_ci(values, 50, np.random.default_rng(0)) == (1.0, 1.0)
    with pytest.raises(ValueError):
        summarize([], 10, 0)


def test_seed_sets_are_dp_test_seeds_and_disjoint():
    cfg = Config()
    test_seeds = seed_list(cfg, "test")
    val_seeds = seed_list(cfg, "val")
    assert test_seeds == list(range(100000, 100050))
    assert val_seeds == list(range(200000, 200020))
    assert seed_list(cfg, "val", 2) == [200000, 200001]


def test_config_yaml_round_trip_and_unknown_key(tmp_path):
    cfg = load_config("configs/teacher_pusht.yaml")
    assert cfg == Config()
    assert from_dict(Config, to_dict(cfg)) == cfg
    bad = tmp_path / "bad.yaml"
    bad.write_text("train:\n  epoch: 3\n")
    with pytest.raises(ValueError, match="Unknown config keys"):
        load_config(bad)
    smoke = load_config("configs/smoke_pusht.yaml")
    assert smoke.unet.down_dims == (16, 32, 64)


def test_checkpoint_round_trip_builds_identical_policy(tmp_path):
    torch.manual_seed(0)
    cfg = tiny_config()
    net = TeacherNet(cfg)
    normalizers = env_normalizers()
    payload = {
        "model": net.state_dict(),
        "ema_model": net.state_dict(),
        "ema_step": 3,
        "epoch": 1,
        "normalizers": normalizers_to_dict(normalizers),
        "config": to_dict(cfg),
        "manifest": {"git_hash": None},
    }
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, payload)
    loaded = load_checkpoint(path)
    assert loaded["format_version"] == CHECKPOINT_FORMAT_VERSION
    policy, loaded_cfg, _ = policy_from_checkpoint(loaded, "cpu", num_steps=2)
    assert loaded_cfg == cfg
    rng = np.random.default_rng(0)
    history = [fake_obs(rng), fake_obs(rng)]
    direct = Policy(net, normalizers, cfg, "cpu").act(
        history, torch.Generator().manual_seed(1)
    )
    restored = policy.act(history, torch.Generator().manual_seed(1))
    assert np.allclose(direct, restored)
