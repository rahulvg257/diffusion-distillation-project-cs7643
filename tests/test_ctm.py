"""CTM student (final Secs. 2-3): parameterization, warm start, dropout, time
samplers, the analytic Gaussian case, gradient routing and the adaptive weight."""

import math
import os
from pathlib import Path

import pytest
import torch

from diff_dist.config import Config, EDMConfig, LossConfig, StudentConfig, UNetConfig
from diff_dist.models.ctm import (
    CTMJump,
    balanced_backward,
    distillation_levels,
    dsm_ramp_time,
    sample_dsm_times,
    sample_level_indices,
    student_loss,
    update_target,
    warm_start,
    warm_start_state,
)
from diff_dist.models.edm import (
    clipped,
    heun_sample,
    heun_step,
    karras_sigmas,
    loss_weight,
    precondition_coeffs,
    pseudo_huber_constant,
    sample_sigmas,
)
from diff_dist.models.unet1d import (
    ConditionalResidualBlock1D,
    UNet1D,
    generator_dropout,
)
from diff_dist.policy import ACTION_DIM, StudentNet, TeacherNet, conditioning_dim

TINY_WIDTHS = (8, 16, 32)
SIGMA_DATA = 0.5
EDM = EDMConfig()
T_P = 16
COND_DIM = 132
DROPOUT = 0.2
REAL_TEACHER_CHECKPOINT = Path("outputs/teacher_pusht_seed42/checkpoints/best.pt")
REAL_TEACHER_ENV_FLAG = "DIFF_DIST_TEST_REAL_TEACHER"


def tiny_config() -> Config:
    cfg = Config()
    cfg.unet = UNetConfig(down_dims=TINY_WIDTHS)
    return cfg


def tiny_teacher(seed: int = 0, output_gain: float = 1.0) -> TeacherNet:
    """Randomly initialised tiny teacher; ``output_gain`` scales its raw output."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        net = TeacherNet(tiny_config())
    with torch.no_grad():
        net.unet.last_layer_weight.mul_(output_gain)
        net.unet.final_conv[-1].bias.mul_(output_gain)
    return net.requires_grad_(False).eval()


def warm_started_student(teacher: TeacherNet) -> StudentNet:
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(1)
        student = StudentNet(tiny_config())
    warm_start(student.unet, teacher.unet, T_P, torch.Generator().manual_seed(0))
    return student


def random_inputs(batch: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, T_P, ACTION_DIM, generator=gen)
    cond = torch.randn(batch, COND_DIM, generator=gen)
    return x, cond, gen


class RecordingNetwork(torch.nn.Module):
    """Raw-network stand-in returning a constant and recording its inputs."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value
        self.calls: list[dict] = []

    def forward(self, x, c_noise, global_cond, c_noise_stop, dropout_rate, dropout_rng):
        self.calls.append({"x": x, "c_noise": c_noise, "c_noise_stop": c_noise_stop})
        return torch.full_like(x, self.value)


# ----- parameterization --------------------------------------------------------------
def test_jump_to_same_level_is_the_identity_exactly():
    teacher = tiny_teacher()
    student = warm_started_student(teacher)
    x, cond, gen = random_inputs(5)
    t = torch.tensor([80.0, 3.7, 0.5, 0.0123, 0.002])
    with torch.no_grad():
        assert torch.equal(student.jump(80.0 * x, t, t, cond), 80.0 * x)
        # Also with dropout on, i.e. for any network output.
        dropped = student.jump(x, t, t, cond, DROPOUT, torch.Generator().manual_seed(3))
    assert torch.equal(dropped, x)


def test_jump_to_sigma_min_matches_hand_computation():
    raw_value = 0.3
    network = RecordingNetwork(raw_value)
    jump = CTMJump(network, SIGMA_DATA)
    t_value, s_value = 2.0, EDM.sigma_min
    x = torch.ones(1, T_P, ACTION_DIM, dtype=torch.float64)
    t = torch.tensor([t_value], dtype=torch.float64)
    s = torch.tensor([s_value], dtype=torch.float64)
    out = jump(x, t, s, torch.zeros(1, COND_DIM, dtype=torch.float64))
    # Eq. 1 by hand: sigma_data = 0.5, t = 2.
    c_skip = 0.25 / 4.25
    c_out = 2.0 * 0.5 / math.sqrt(4.25)
    c_in = 1.0 / math.sqrt(4.25)
    g = c_skip * 1.0 + c_out * raw_value
    # Eq. 2 by hand: s / t = 0.001.
    expected = (s_value / t_value) * 1.0 + (1.0 - s_value / t_value) * g
    assert torch.allclose(out, torch.full_like(x, expected), rtol=0, atol=1e-14)
    (call,) = network.calls
    assert call["x"].shape == (1, ACTION_DIM, T_P)  # channel-first at the network
    assert torch.allclose(call["x"], torch.full_like(call["x"], c_in), atol=1e-14)
    assert call["c_noise"].item() == pytest.approx(0.25 * math.log(t_value))
    assert call["c_noise_stop"].item() == pytest.approx(0.25 * math.log(s_value))


def test_jump_accepts_per_sample_levels():
    teacher = tiny_teacher()
    student = warm_started_student(teacher)
    x, cond, _ = random_inputs(3)
    t = torch.tensor([80.0, 1.0, 0.1])
    s = torch.tensor([0.002, 0.5, 0.1])
    with torch.no_grad():
        batched = student.jump(x, t, s, cond)
        g_batched = student.jump.denoise(x, t, s, cond)
    assert batched.shape == g_batched.shape == (3, T_P, ACTION_DIM)
    for b in range(3):
        with torch.no_grad():
            single = student.jump(
                x[b : b + 1], t[b : b + 1], s[b : b + 1], cond[b : b + 1]
            )
        assert torch.allclose(batched[b], single[0], rtol=1e-5, atol=1e-6)


# ----- warm start --------------------------------------------------------------------
def test_warm_start_reproduces_teacher_network_for_any_stop_level():
    teacher = tiny_teacher()
    student = warm_started_student(teacher)
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(4, ACTION_DIM, T_P, generator=gen)
    start = torch.randn(4, generator=gen)
    cond = torch.randn(4, COND_DIM, generator=gen)
    with torch.no_grad():
        reference = teacher.unet(x, start, cond)
        for _ in range(3):
            stop = 3.0 * torch.randn(4, generator=gen)
            warm = student.unet(x, start, cond, stop)
            assert torch.allclose(warm, reference, rtol=1e-5, atol=1e-6)
    # Only the FiLM weights changed shape, by 128 zero columns after the first 128.
    teacher_state = teacher.unet.state_dict()
    for name, tensor in student.unet.state_dict().items():
        source = teacher_state[name]
        if tensor.shape == source.shape:
            assert torch.equal(tensor, source)
            continue
        assert name.endswith("film.1.weight")
        assert tensor.shape == (source.shape[0], 128 + 128 + COND_DIM)
        assert torch.equal(tensor[:, :128], source[:, :128])
        assert torch.equal(tensor[:, 128:256], torch.zeros(source.shape[0], 128))
        assert torch.equal(tensor[:, 256:], source[:, 128:])


def test_warm_start_identity_check_fails_loudly_on_a_wrong_copy(monkeypatch):
    teacher = tiny_teacher()
    student = StudentNet(tiny_config())

    def corrupted(teacher_state, student_state, noise_embed_dim):
        state = warm_start_state(teacher_state, student_state, noise_embed_dim)
        name = next(n for n in state if n.endswith("film.1.weight"))
        state[name][:, 128:256] = 1.0  # stop-level columns no longer zero
        return state

    monkeypatch.setattr("diff_dist.models.ctm.warm_start_state", corrupted)
    with pytest.raises(RuntimeError, match="Warm-start identity violated"):
        warm_start(student.unet, teacher.unet, T_P, torch.Generator().manual_seed(0))


def test_warm_started_g_is_the_unclipped_teacher_denoiser():
    teacher = tiny_teacher()
    student = warm_started_student(teacher)
    x, cond, _ = random_inputs(4)
    t = torch.tensor([80.0, 5.0, 0.7, 0.01])
    s = torch.tensor([0.002, 5.0, 0.01, 0.002])
    with torch.no_grad():
        denoised = teacher.denoiser(x, t, cond)
        g = student.jump.denoise(x, t, s, cond)
        jumped = student.jump(x, t, s, cond)
    assert torch.allclose(g, denoised, rtol=1e-5, atol=1e-6)
    ratio = (s / t)[:, None, None]
    euler_unclipped = ratio * x + (1.0 - ratio) * denoised
    assert torch.allclose(jumped, euler_unclipped, rtol=1e-5, atol=1e-6)


def test_warm_start_differs_from_clipped_euler_step_by_the_clipping_term():
    teacher = tiny_teacher(output_gain=20.0)  # pushes D outside [-1, 1]
    student = warm_started_student(teacher)
    x, cond, _ = random_inputs(4)
    t = torch.tensor([80.0, 20.0, 5.0, 1.0])
    s = torch.tensor([0.002, 1.0, 0.5, 0.002])
    with torch.no_grad():
        denoised = teacher.denoiser(x, t, cond)
        clipped_denoised = denoised.clamp(-1.0, 1.0)
        jumped = student.jump(x, t, s, cond)
    assert (denoised != clipped_denoised).any()  # clipping is active
    ratio = (s / t)[:, None, None]
    euler_clipped = ratio * x + (1.0 - ratio) * clipped_denoised
    expected = (1.0 - ratio) * (denoised - clipped_denoised)
    assert torch.allclose(jumped - euler_clipped, expected, rtol=1e-4, atol=1e-5)


def test_teacher_configured_unet_is_unchanged_and_loads_teacher_state():
    cfg = tiny_config()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        teacher_unet = UNet1D(cfg.unet, ACTION_DIM, conditioning_dim(cfg))
    state = teacher_unet.state_dict()
    # The teacher's FiLM layers read [noise embedding | conditioning] = 128 + 132.
    film = [v for k, v in state.items() if k.endswith("film.1.weight")]
    assert len(film) == 12 and all(w.shape[1] == 128 + COND_DIM for w in film)
    assert not teacher_unet.stop_level_input
    assert not any("stop" in name or "dropout" in name for name in state)
    fresh = UNet1D(cfg.unet, ACTION_DIM, conditioning_dim(cfg))
    fresh.load_state_dict(state, strict=True)
    student_unet = UNet1D(
        cfg.unet, ACTION_DIM, conditioning_dim(cfg), stop_level_input=True
    )
    assert set(student_unet.state_dict()) == set(state)
    with pytest.raises(RuntimeError, match="size mismatch"):
        student_unet.load_state_dict(state)
    with pytest.raises(ValueError):
        teacher_unet(torch.zeros(1, 2, T_P), torch.zeros(1), torch.zeros(1, 132), 1.0)
    with pytest.raises(ValueError):
        student_unet(torch.zeros(1, 2, T_P), torch.zeros(1), torch.zeros(1, 132))


@pytest.mark.skipif(
    os.environ.get(REAL_TEACHER_ENV_FLAG) != "1"
    or not REAL_TEACHER_CHECKPOINT.is_file(),
    reason=f"set {REAL_TEACHER_ENV_FLAG}=1 to load the 4.2 GB teacher checkpoint",
)
def test_stored_teacher_checkpoint_loads_and_warm_starts():
    from diff_dist.checkpoint import load_checkpoint, teacher_net_from_checkpoint

    payload = load_checkpoint(REAL_TEACHER_CHECKPOINT)
    teacher, cfg, _ = teacher_net_from_checkpoint(payload)  # strict load
    del payload
    student = StudentNet(cfg)
    deviation = warm_start(
        student.unet,
        teacher.unet,
        cfg.data.pred_horizon,
        torch.Generator().manual_seed(0),
    )
    assert deviation < 1e-3


# ----- dropout -----------------------------------------------------------------------
def test_dropout_masks_come_only_from_the_supplied_generator():
    x = torch.ones(4, 8, 16)
    gen = torch.Generator().manual_seed(11)
    before = gen.get_state()
    global_before = torch.get_rng_state()
    dropped = generator_dropout(x, DROPOUT, gen)
    assert torch.equal(torch.get_rng_state(), global_before)
    assert not torch.equal(gen.get_state(), before)
    # Element-wise mask, kept values rescaled by 1 / (1 - p).
    assert dropped.unique().tolist() == pytest.approx([0.0, 1.0 / (1.0 - DROPOUT)])
    assert 0.1 < (dropped == 0).float().mean().item() < 0.3
    again = generator_dropout(x, DROPOUT, torch.Generator().manual_seed(11))
    assert torch.equal(dropped, again)
    assert not torch.equal(dropped, generator_dropout(x, DROPOUT, gen))  # new mask
    # Rate 0 draws nothing and returns the input itself.
    state = gen.get_state()
    assert generator_dropout(x, 0.0, gen) is x
    assert torch.equal(gen.get_state(), state)
    with pytest.raises(ValueError):
        generator_dropout(x, DROPOUT, None)


def test_dropout_rate_reaches_every_residual_block_and_ignores_module_mode():
    teacher = tiny_teacher()
    student = warm_started_student(teacher)
    blocks = [
        m for m in student.unet.modules() if isinstance(m, ConditionalResidualBlock1D)
    ]
    assert len(blocks) == 12  # 6 down, 2 middle, 4 up
    seen: dict[int, tuple] = {}

    def record(module, args):
        seen[id(module)] = args[2:]

    for block in blocks:
        block.register_forward_pre_hook(record)
    x, cond, _ = random_inputs(2)
    t = torch.tensor([10.0, 1.0])
    s = torch.tensor([1.0, 0.002])
    gen = torch.Generator().manual_seed(5)
    student.eval()  # module mode must not switch the masks off
    with torch.no_grad():
        dropped = student.jump(x, t, s, cond, DROPOUT, gen)
    assert len(seen) == 12
    assert all(args == (DROPOUT, gen) for args in seen.values())
    assert {id(b) for b in student.unet.mid_modules} <= set(seen)
    student.train()  # ... and must not switch them on
    seen.clear()
    state = gen.get_state()
    with torch.no_grad():
        plain_train = student.jump(x, t, s, cond)
        student.eval()
        plain_eval = student.jump(x, t, s, cond)
    assert all(args == (0.0, None) for args in seen.values())
    assert torch.equal(gen.get_state(), state)
    assert torch.equal(plain_train, plain_eval)
    assert not torch.allclose(dropped, plain_eval)
    # Independent masks per pass: two passes from one generator differ; the same
    # generator state reproduces a pass exactly.
    with torch.no_grad():
        first = student.jump(x, t, s, cond, DROPOUT, torch.Generator().manual_seed(9))
        gen9 = torch.Generator().manual_seed(9)
        repeat = student.jump(x, t, s, cond, DROPOUT, gen9)
        second = student.jump(x, t, s, cond, DROPOUT, gen9)
    assert torch.equal(first, repeat)
    assert not torch.equal(first, second)


def test_teacher_forward_never_uses_dropout():
    teacher = tiny_teacher()
    seen: list[tuple] = []
    for module in teacher.unet.modules():
        if isinstance(module, ConditionalResidualBlock1D):
            module.register_forward_pre_hook(lambda m, args: seen.append(args[2:]))
    x, cond, _ = random_inputs(2)
    with torch.no_grad():
        teacher.denoiser(x, torch.tensor([1.0, 2.0]), cond)
    assert len(seen) == 12 and all(args == (0.0, None) for args in seen)


# ----- time samplers -----------------------------------------------------------------
@pytest.mark.parametrize("n_levels", [2, 6, 18])
def test_level_indices_are_admissible_and_cover_every_pair(n_levels):
    gen = torch.Generator().manual_seed(0)
    n, m = sample_level_indices(40000, n_levels, gen, "cpu")
    assert (n >= 0).all() and (n + 1 <= m).all() and (m <= n_levels - 1).all()
    pairs = set(zip(n.tolist(), m.tolist()))
    expected = {(i, j) for i in range(n_levels - 1) for j in range(i + 1, n_levels)}
    assert pairs == expected
    # n is uniform over its M - 1 values and m uniform given n.
    counts = torch.bincount(n, minlength=n_levels - 1).float() / n.shape[0]
    assert torch.allclose(
        counts, torch.full_like(counts, 1 / (n_levels - 1)), atol=0.02
    )
    given_first = m[n == 0]
    share = torch.bincount(given_first, minlength=n_levels)[1:].float()
    share = share / given_first.shape[0]
    assert torch.allclose(share, torch.full_like(share, 1 / (n_levels - 1)), atol=0.03)


def test_distillation_grid_is_the_teacher_sampling_grid():
    levels = distillation_levels(18, EDM)
    assert levels.shape == (18,)
    assert torch.equal(levels, karras_sigmas(18, EDM)[:-1])
    assert levels[0].item() == pytest.approx(80.0) and levels[-1].item() > 0
    # Final Sec. 3.1 quotes 80, 57.6, 40.8, ..., 0.0075, 0.002.
    assert levels[1].item() == pytest.approx(57.6, abs=0.05)
    assert levels[2].item() == pytest.approx(40.8, abs=0.05)
    assert levels[-2].item() == pytest.approx(0.0075, abs=5e-5)
    # In float32 the grid end points are the constants the student samples with.
    as_float32 = levels.to(torch.float32)
    assert as_float32[0].item() == torch.tensor(EDM.sigma_max).item()
    assert as_float32[-1].item() == torch.tensor(EDM.sigma_min).item()
    with pytest.raises(ValueError):
        distillation_levels(1, EDM)


@pytest.mark.parametrize("batch", [1, 7, 64])
def test_dsm_times_split_half_ramp_half_lognormal(batch):
    ramp_max = StudentConfig().dsm_ramp_max
    times = sample_dsm_times(
        batch, EDM, ramp_max, torch.Generator().manual_seed(4), "cpu"
    )
    n_ramp = math.ceil(batch / 2)
    assert times.shape == (batch,)
    lowest = dsm_ramp_time(ramp_max, EDM)
    # xi = 0.7 on the Karras ramp: (80^(1/7) + 0.7 (0.002^(1/7) - 80^(1/7)))^7.
    by_hand = (80.0 ** (1 / 7) + 0.7 * (0.002 ** (1 / 7) - 80.0 ** (1 / 7))) ** 7
    assert lowest == pytest.approx(by_hand) and lowest == pytest.approx(
        0.3183, abs=1e-4
    )
    ramp = times[:n_ramp]
    assert (ramp >= lowest * (1 - 1e-5)).all() and (ramp <= EDM.sigma_max).all()
    # Same draws by hand: xi first, then the teacher's log-normal sampler.
    gen = torch.Generator().manual_seed(4)
    xi = ramp_max * torch.rand(n_ramp, generator=gen)
    assert torch.equal(ramp, dsm_ramp_time(xi, EDM))
    assert torch.equal(times[n_ramp:], sample_sigmas(batch - n_ramp, EDM, gen, "cpu"))


def test_dsm_lognormal_half_is_not_clamped_to_the_grid():
    gen = torch.Generator().manual_seed(0)
    low = sample_dsm_times(2000, EDMConfig(p_mean=-9.0), 0.7, gen, "cpu")[1000:]
    high = sample_dsm_times(2000, EDMConfig(p_mean=6.0), 0.7, gen, "cpu")[1000:]
    assert (low < EDM.sigma_min).any() and (low > 0).all()
    assert (high > EDM.sigma_max).any()


# ----- analytic Gaussian -------------------------------------------------------------
def exact_jump(x: torch.Tensor, t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Exact ODE jump for data N(0, sigma_data^2): x sqrt((s^2+sd^2)/(t^2+sd^2))."""
    ratio = torch.sqrt((s**2 + SIGMA_DATA**2) / (t**2 + SIGMA_DATA**2))
    return ratio[:, None, None] * x


def gaussian_denoiser(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return x * (SIGMA_DATA**2 / (SIGMA_DATA**2 + sigma**2))[:, None, None]


def test_exact_gaussian_jump_matches_its_g_form_and_denoiser_limit():
    x = torch.ones(1, 1, 1, dtype=torch.float64)
    t = torch.tensor([2.0], dtype=torch.float64)
    for s_value in (1.0, 1.9, 1.999, 1.999999):
        s = torch.tensor([s_value], dtype=torch.float64)
        r = torch.sqrt((s**2 + SIGMA_DATA**2) / (t**2 + SIGMA_DATA**2))
        g_star = x * (r - s / t) / (1 - s / t)
        # Eq. 2 with g* gives the exact jump.
        assert torch.allclose((s / t) * x + (1 - s / t) * g_star, exact_jump(x, t, s))
    # g* -> D as s -> t.
    assert g_star.item() == pytest.approx(gaussian_denoiser(x, t).item(), abs=1e-6)


def test_consistency_loss_vanishes_for_the_exact_gaussian_jump():
    levels = distillation_levels(18, EDM)
    gen = torch.Generator().manual_seed(2)
    actions = SIGMA_DATA * torch.randn(64, T_P, 2, generator=gen, dtype=torch.float64)

    def diagonal(x, t, s):
        return gaussian_denoiser(x, t)

    out = student_loss(
        actions,
        exact_jump,
        diagonal,
        exact_jump,
        exact_jump,  # the exact jump t -> u in place of the teacher step
        levels,
        EDM,
        LossConfig(),
        StudentConfig(),
        gen,
    )
    assert out.loss_ctm.item() == pytest.approx(0.0, abs=1e-12)
    assert out.step_discrepancy.item() == pytest.approx(0.0, abs=1e-12)
    assert out.loss_dsm.item() > 0  # the denoiser cannot recover a noised sample

    def heun(x, t, u):
        return heun_step(gaussian_denoiser, x, t, u)

    with_heun = student_loss(
        actions,
        exact_jump,
        diagonal,
        exact_jump,
        heun,
        levels,
        EDM,
        LossConfig(),
        StudentConfig(),
        torch.Generator().manual_seed(2),
    )
    assert with_heun.loss_ctm.item() > 1e-6  # the discrete solver is not exact


def test_heun_step_local_error_is_third_order():
    x = torch.ones(1, 1, 1, dtype=torch.float64)
    t = torch.tensor([1.0], dtype=torch.float64)
    errors = []
    for h in (0.2, 0.1, 0.05, 0.025, 0.0125):
        u = t - h
        step = heun_step(gaussian_denoiser, x, t, u)
        errors.append((step - exact_jump(x, t, u)).abs().item())
    ratios = [a / b for a, b in zip(errors, errors[1:])]
    # Halving the step divides the one-step error by 2^3.
    assert all(6.5 < ratio < 9.5 for ratio in ratios), ratios
    assert ratios[-1] == pytest.approx(8.0, abs=0.4)


# ----- teacher step ------------------------------------------------------------------
def committed_heun_sample(denoise, x_init, sigmas):
    """The loop of ``heun_sample`` as committed at 1b11508, copied verbatim.

    Frozen reference from before ``heun_step`` was factored out, so that the
    refactored sampler is compared with code that does not share its helpers.
    """
    batch = x_init.shape[0]
    x = x_init
    trajectory = [x]
    for i in range(sigmas.shape[0] - 1):
        t_cur = sigmas[i].to(device=x.device, dtype=x.dtype)
        t_next = sigmas[i + 1].to(device=x.device, dtype=x.dtype)
        sigma_cur = t_cur.expand(batch)
        slope = (x - denoise(x, sigma_cur)) / t_cur
        x_next = x + (t_next - t_cur) * slope
        if t_next != 0:
            sigma_next = t_next.expand(batch)
            slope_next = (x_next - denoise(x_next, sigma_next)) / t_next
            x_next = x + (t_next - t_cur) * 0.5 * (slope + slope_next)
        x = x_next
        trajectory.append(x)
    return trajectory


@pytest.mark.parametrize("num_steps", [1, 2, 4, 8, 18])
def test_refactored_heun_sample_equals_the_committed_loop_bit_for_bit(num_steps):
    teacher = tiny_teacher(output_gain=5.0)
    sigmas = karras_sigmas(num_steps, EDM)
    for seed in range(3):
        x, cond, _ = random_inputs(3, seed=seed)
        x0 = EDM.sigma_max * x
        for denoise in (
            lambda x, sigma: teacher.denoiser(x, sigma, cond),
            clipped(lambda x, sigma: teacher.denoiser(x, sigma, cond)),
        ):
            with torch.no_grad():
                reference = committed_heun_sample(denoise, x0, sigmas)
                trajectory = heun_sample(denoise, x0, sigmas, return_trajectory=True)
                final = heun_sample(denoise, x0, sigmas)
            assert len(trajectory) == len(reference) == num_steps + 1
            for ours, theirs in zip(trajectory, reference):
                assert torch.equal(ours, theirs)
            assert torch.equal(final, reference[-1])


def test_chained_heun_steps_equal_heun_sample_bit_for_bit():
    teacher = tiny_teacher(output_gain=5.0)
    x, cond, gen = random_inputs(3)
    x0 = EDM.sigma_max * x
    denoise = clipped(lambda x, sigma: teacher.denoiser(x, sigma, cond))
    with torch.no_grad():
        trajectory = heun_sample(
            denoise, x0, karras_sigmas(18, EDM), return_trajectory=True
        )
        levels = distillation_levels(18, EDM).to(torch.float32)
        chained = [x0]
        for i in range(17):
            chained.append(
                heun_step(
                    denoise, chained[-1], levels[i].expand(3), levels[i + 1].expand(3)
                )
            )
    assert len(trajectory) == 19
    for i in range(18):
        assert torch.equal(chained[i], trajectory[i]), i


# ----- gradient routing --------------------------------------------------------------
class Routing:
    """Tiny teacher, warm-started student and frozen target with loss closures."""

    def __init__(self, dropout: float = DROPOUT) -> None:
        self.teacher = tiny_teacher(output_gain=3.0)
        # The teacher's parameters are left requiring gradient on purpose: the
        # loss itself must keep them out of the graph.
        self.teacher.requires_grad_(True)
        self.student = warm_started_student(self.teacher)
        self.target = warm_started_student(self.teacher).requires_grad_(False)
        update_target(self.target, self.student, 0.0)
        self.actions, self.cond, _ = random_inputs(8, seed=3)
        self.actions = self.actions.clamp(-1, 1)
        self.dropout = dropout
        self.dropout_rng = torch.Generator().manual_seed(21)
        self.levels = distillation_levels(18, EDM).to(torch.float32)
        self.calls = {
            "student_jump": 0,
            "student_denoise": 0,
            "target": 0,
            "teacher": 0,
        }

    def student_jump(self, x, t, s):
        self.calls["student_jump"] += 1
        return self.student.jump(x, t, s, self.cond, self.dropout, self.dropout_rng)

    def student_denoise(self, x, t, s):
        self.calls["student_denoise"] += 1
        return self.student.jump.denoise(
            x, t, s, self.cond, self.dropout, self.dropout_rng
        )

    def target_jump(self, x, t, s):
        self.calls["target"] += 1
        return self.target.jump(x, t, s, self.cond, self.dropout, self.dropout_rng)

    def teacher_step(self, x, t, u):
        self.calls["teacher"] += 1
        denoise = clipped(lambda x, sigma: self.teacher.denoiser(x, sigma, self.cond))
        return heun_step(denoise, x, t, u)

    def losses(self, target_jump=None, seed: int = 0, student_cfg=None):
        return student_loss(
            self.actions,
            self.student_jump,
            self.student_denoise,
            self.target_jump if target_jump is None else target_jump,
            self.teacher_step,
            self.levels,
            EDM,
            LossConfig(),
            StudentConfig() if student_cfg is None else student_cfg,
            torch.Generator().manual_seed(seed),
        )


def test_consistency_gradient_reaches_only_the_online_student():
    routing = Routing()
    out = routing.losses()
    assert routing.calls == {
        "student_jump": 1,
        "student_denoise": 1,
        "target": 3,
        "teacher": 1,
    }
    assert torch.isfinite(out.loss_ctm) and out.loss_ctm.item() > 0
    out.loss_ctm.backward()
    grads = [p.grad for p in routing.student.parameters()]
    assert all(g is not None for g in grads)
    assert sum(g.abs().sum().item() for g in grads) > 0
    assert all(p.grad is None for p in routing.target.parameters())
    assert all(p.grad is None for p in routing.teacher.parameters())
    assert not out.step_discrepancy.requires_grad


def test_consistency_gradient_passes_through_the_transport_input():
    routing = Routing()

    def detached_input(x, t, s):
        return routing.target_jump(x.detach(), t, s)

    out = routing.losses(target_jump=detached_input)
    # With line 6's input detached nothing connects the loss to the student.
    assert not out.loss_ctm.requires_grad
    assert out.loss_dsm.requires_grad
    # The undetached loss has the same value (same generators) and a gradient.
    reference = Routing().losses()
    assert reference.loss_ctm.requires_grad
    assert out.loss_ctm.item() == pytest.approx(reference.loss_ctm.item(), rel=1e-6)


def test_student_jump_itself_does_not_clip():
    """The jump handed to the loss is unclipped; the loss values are checked by
    ``test_loss_values_are_computed_from_unclipped_student_outputs``."""
    routing = Routing(dropout=0.0)
    seen: list[torch.Tensor] = []
    original = routing.student_jump

    def spy(x, t, s):
        out = original(x, t, s)
        seen.append(out.detach())
        return out

    routing.student_jump = spy
    routing.losses()
    # The teacher's raw output was scaled up, so an unclipped jump leaves [-1, 1].
    assert seen[0].abs().max() > 1.0


def test_loss_values_are_computed_from_unclipped_student_outputs():
    """Clipping anywhere inside ``student_loss`` would change these values.

    The student returns the constant 5 (outside [-1, 1]), the target transport
    is the identity and the teacher step returns 0, so every distance in final
    Alg. 3 is d(5 * 1, 0) over the 32 coordinates; a clipped student output
    would give d(1 * 1, 0) instead.
    """
    batch, value, seed = 6, 5.0, 3
    actions = torch.zeros(batch, T_P, ACTION_DIM, dtype=torch.float64)
    levels = distillation_levels(18, EDM)
    cfg = StudentConfig()

    def out_of_range(x, t, s):
        return torch.full_like(x, value)

    def identity(x, t, s):
        return x

    def zero_step(x, t, u):
        return torch.zeros_like(x)

    out = student_loss(
        actions,
        out_of_range,
        out_of_range,
        identity,
        zero_step,
        levels,
        EDM,
        LossConfig(),
        cfg,
        torch.Generator().manual_seed(seed),
    )
    n_coords = T_P * ACTION_DIM
    c_h = pseudo_huber_constant(LossConfig(), n_coords)
    unclipped = math.sqrt(n_coords * value**2 + c_h**2) - c_h
    if_clipped = math.sqrt(n_coords * 1.0**2 + c_h**2) - c_h
    assert unclipped > 4 * if_clipped
    # Lines 4-8: x_est is the student's output, x_tgt the teacher step's.
    assert out.loss_ctm.item() == pytest.approx(unclipped, rel=1e-12)
    assert out.step_discrepancy.item() == pytest.approx(unclipped, rel=1e-12)
    # Line 11: mean of lambda(t') d(g, A), with t' redrawn by hand from the same
    # generator state (n and m, epsilon, then the DSM times).
    gen = torch.Generator().manual_seed(seed)
    sample_level_indices(batch, 18, gen, "cpu")
    torch.randn(actions.shape, generator=gen, dtype=torch.float64)
    times = sample_dsm_times(batch, EDM, cfg.dsm_ramp_max, gen, "cpu").double()
    expected_dsm = (loss_weight(times, SIGMA_DATA) * unclipped).mean().item()
    assert out.loss_dsm.item() == pytest.approx(expected_dsm, rel=1e-12)
    # The same holds when the DSM term regresses the jump instead of g.
    jump_cfg = StudentConfig(dsm_target="jump_to_min")
    jump_out = student_loss(
        actions,
        out_of_range,
        identity,
        identity,
        zero_step,
        levels,
        EDM,
        LossConfig(),
        jump_cfg,
        torch.Generator().manual_seed(seed),
    )
    clamped_times = torch.maximum(times, levels[-1])
    expected_jump = (loss_weight(clamped_times, SIGMA_DATA) * unclipped).mean().item()
    assert jump_out.loss_dsm.item() == pytest.approx(expected_jump, rel=1e-12)


def test_jump_to_min_option_regresses_the_jump_with_times_above_sigma_min():
    routing = Routing()
    cfg = StudentConfig(dsm_target="jump_to_min")
    out = routing.losses(student_cfg=cfg)
    # Line 4 and the DSM term both use the jump; the diagonal g is not called.
    assert routing.calls["student_jump"] == 2 and routing.calls["student_denoise"] == 0
    assert torch.isfinite(out.loss_dsm)


# ----- adaptive weight ---------------------------------------------------------------
def reference_gradients(routing: Routing, out) -> tuple[list, list]:
    params = list(routing.student.parameters())
    g_c = torch.autograd.grad(out.loss_ctm, params, retain_graph=True)
    g_d = torch.autograd.grad(out.loss_dsm, params, retain_graph=True)
    return list(g_c), list(g_d)


def test_balanced_backward_leaves_g_c_plus_w_g_d_in_the_buffers():
    routing = Routing()
    cfg = StudentConfig()
    out = routing.losses()
    g_c, g_d = reference_gradients(routing, out)
    params = list(routing.student.parameters())
    last = routing.student.unet.last_layer_weight
    last_index = next(i for i, p in enumerate(params) if p is last)
    expected_weight = g_c[last_index].norm() / (
        g_d[last_index].norm() + cfg.adaptive_weight_eps
    )
    # Stale buffers must not leak into the result: they are zeroed exactly once.
    for p in params:
        p.grad = torch.full_like(p, 123.0)
    calls_before = dict(routing.calls)
    stats = balanced_backward(out.loss_ctm, out.loss_dsm, routing.student, last, cfg)
    assert routing.calls == calls_before  # no forward pass is repeated
    assert not stats.weight.requires_grad and stats.weight.grad_fn is None
    assert stats.weight.item() == pytest.approx(expected_weight.item(), rel=1e-5)
    assert stats.ctm_grad_norm.item() == pytest.approx(
        g_c[last_index].norm().item(), rel=1e-5
    )
    assert stats.dsm_grad_norm.item() == pytest.approx(
        g_d[last_index].norm().item(), rel=1e-5
    )
    # Some gradients are exactly zero in exact arithmetic (a bias in front of a
    # GroupNorm), so the absolute tolerance is set by the overall gradient scale;
    # the observed float32 deviation is about 3e-8 of that scale.
    scale = max(g.abs().max().item() for g in g_c + g_d)
    for p, grad_c, grad_d in zip(params, g_c, g_d):
        expected = grad_c + stats.weight * grad_d
        assert torch.allclose(p.grad, expected, rtol=1e-5, atol=1e-6 * scale)
    # The balanced last-layer gradients have equal norms by construction.
    assert (stats.weight * g_d[last_index]).norm().item() == pytest.approx(
        g_c[last_index].norm().item(), rel=1e-4
    )


def test_balanced_backward_with_fixed_weight_and_scales():
    routing = Routing()
    cfg = StudentConfig(dsm_weight=0.25, ctm_scale=2.0, dsm_scale=3.0)
    out = routing.losses()
    g_c, g_d = reference_gradients(routing, out)
    last = routing.student.unet.last_layer_weight
    stats = balanced_backward(out.loss_ctm, out.loss_dsm, routing.student, last, cfg)
    assert stats.weight.item() == 0.25
    scale = max(g.abs().max().item() for g in g_c + g_d)
    for p, grad_c, grad_d in zip(routing.student.parameters(), g_c, g_d):
        expected = 2.0 * grad_c + 3.0 * 0.25 * grad_d
        assert torch.allclose(p.grad, expected, rtol=1e-5, atol=1e-6 * scale)


def test_target_update_copies_exactly_at_zero_decay_and_blends_otherwise():
    teacher = tiny_teacher()
    online = warm_started_student(teacher)
    target = warm_started_student(teacher).requires_grad_(False)
    with torch.no_grad():
        for p in online.parameters():
            p.add_(1.0)
    before = [p.clone() for p in target.parameters()]
    update_target(target, online, 0.0)
    for tp, p in zip(target.parameters(), online.parameters()):
        assert torch.equal(tp, p)
    for tp, b in zip(target.parameters(), before):
        tp.data.copy_(b)
    update_target(target, online, 0.9)
    for tp, p, b in zip(target.parameters(), online.parameters(), before):
        assert torch.allclose(tp, 0.9 * b + 0.1 * p, atol=1e-6)


def test_precondition_coefficients_are_shared_with_the_teacher():
    # Eq. 1 uses the teacher's c_skip, c_out, c_in and c_noise (M-Eqs. 1-3).
    network = RecordingNetwork(0.0)
    jump = CTMJump(network, SIGMA_DATA)
    x = torch.randn(3, T_P, 2, generator=torch.Generator().manual_seed(0))
    t = torch.tensor([0.05, 1.0, 30.0])
    g = jump.denoise(x, t, t, torch.zeros(3, COND_DIM))
    c_skip, _, c_in, c_noise = precondition_coeffs(t, SIGMA_DATA)
    assert torch.allclose(g, c_skip[:, None, None] * x)
    assert torch.equal(network.calls[0]["c_noise"], c_noise)
    assert torch.equal(network.calls[0]["c_noise_stop"], c_noise)
    assert torch.allclose(
        network.calls[0]["x"], (c_in[:, None, None] * x).transpose(1, 2)
    )
