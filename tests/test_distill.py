"""TrainStudent (final Alg. 4): construction checks, one update, modes and crops,
dropout and resume, checkpoint contents and evaluation of a student checkpoint."""

import copy
import json
import shutil

import numpy as np
import pytest
import torch

from diff_dist.checkpoint import (
    check_teacher_reference,
    load_checkpoint,
    student_net_from_checkpoint,
)
from diff_dist.config import Config, UNetConfig
from diff_dist.distill import (
    DistillTrainer,
    assert_frozen_eval,
    derived_seed,
    student_teacher_config_mismatches,
)
from diff_dist.evaluate import run_evaluation
from diff_dist.models.unet1d import ConditionalResidualBlock1D
from diff_dist.train import Trainer

from test_train_resume import TINY_WIDTHS, write_synthetic_store

DROPOUT = 0.2


def base_config(store, output_dir) -> Config:
    cfg = Config()
    cfg.data.zarr_path = str(store)
    cfg.data.val_fraction = 0.34  # one of three episodes held out
    cfg.data.num_workers = 0
    cfg.data.pin_memory = False
    cfg.unet = UNetConfig(down_dims=TINY_WIDTHS)
    cfg.train.device = "cpu"
    cfg.train.epochs = 2
    cfg.train.validate_every_epochs = 2
    cfg.train.batch_size = 4
    cfg.train.output_dir = str(output_dir)
    cfg.optim.warmup_steps = 1
    cfg.eval.n_val = 1
    cfg.eval.max_steps = 9
    cfg.eval.bootstrap_samples = 10
    return cfg


@pytest.fixture(scope="module")
def teacher_run(tmp_path_factory):
    """One tiny teacher checkpoint (random weights) shared by this module."""
    root = tmp_path_factory.mktemp("distill")
    store = root / "store.zarr"
    write_synthetic_store(store, np.random.default_rng(0))
    cfg = base_config(store, root / "teacher")
    trainer = Trainer(cfg)
    trainer.epoch = 1
    checkpoint = trainer.save()
    (checkpoint.parent / "latest.pt").unlink()  # keep one copy on disk
    yield cfg, checkpoint, root
    shutil.rmtree(root)  # the ~190 MB checkpoint must not outlive the module


@pytest.fixture
def student_config(teacher_run, tmp_path) -> Config:
    teacher_cfg, checkpoint, _ = teacher_run
    cfg = copy.deepcopy(teacher_cfg)
    cfg.train.output_dir = str(tmp_path / "student")
    cfg.student.teacher_checkpoint = str(checkpoint)
    cfg.sampler.kind = "student"
    return cfg


def run_one_epoch(trainer: DistillTrainer) -> None:
    trainer.epoch += 1
    trainer.train_epoch()


def count_forwards(module: torch.nn.Module, counter: dict, key: str, conds: list):
    def hook(mod, args):
        counter[key] = counter.get(key, 0) + 1
        conds.append(args[2])

    return module.register_forward_pre_hook(hook)


# ----- construction ------------------------------------------------------------------
def test_student_starts_as_the_warm_started_teacher(student_config):
    trainer = DistillTrainer(student_config)
    teacher_state = trainer.teacher.unet.state_dict()
    for net in (trainer.net, trainer.target_net, trainer.ema_net):
        for name, tensor in net.unet.state_dict().items():
            source = teacher_state[name]
            if tensor.shape == source.shape:
                assert torch.equal(tensor, source)
            else:
                assert torch.equal(
                    tensor[:, 128:256], torch.zeros_like(tensor[:, 128:256])
                )
    # Only the student's U-Net is trained; teacher, target and EMA are frozen.
    assert all(p.requires_grad for p in trainer.net.parameters())
    assert not any(p.requires_grad for p in trainer.target_net.parameters())
    assert not any(p.requires_grad for p in trainer.ema_net.parameters())
    assert_frozen_eval(trainer.teacher, "teacher")
    optimized = {
        id(p) for group in trainer.optimizer.param_groups for p in group["params"]
    }
    assert optimized == {id(p) for p in trainer.net.parameters()}
    # The student has no perception encoder of its own (the U-Net's noise MLP is
    # called noise_encoder; the image encoder would appear as trunk / projection).
    assert all(name.startswith("jump.network.") for name in trainer.net.state_dict())
    assert not any("trunk" in name for name in trainer.net.state_dict())
    assert trainer.levels.shape == (18,) and trainer.levels.dtype == torch.float32
    assert (
        trainer.teacher_checkpoint["path"] == student_config.student.teacher_checkpoint
    )
    assert len(trainer.teacher_checkpoint["sha256"]) == 64
    # The dropout stream is separate from the noise/crop stream.
    assert derived_seed(42, 1) != 42
    assert not torch.equal(
        trainer.dropout_rng.get_state(), trainer.device_rng.get_state()
    )


def test_construction_aborts_on_config_or_data_mismatch(student_config, tmp_path):
    for mutate, key in (
        (lambda c: setattr(c.edm, "sigma_data", 0.75), "edm.sigma_data"),
        (lambda c: setattr(c.sampler, "clip_denoised", False), "sampler.clip_denoised"),
        (lambda c: setattr(c.data, "action_horizon", 4), "data.action_horizon"),
        (lambda c: setattr(c.unet, "kernel_size", 3), "unet.kernel_size"),
        (lambda c: setattr(c.encoder, "num_keypoints", 16), "encoder.num_keypoints"),
        (lambda c: setattr(c.loss, "distance", "l2"), "loss.distance"),
        (lambda c: setattr(c.data, "split_seed", 7), "data.split_seed"),
    ):
        cfg = copy.deepcopy(student_config)
        mutate(cfg)
        assert student_teacher_config_mismatches(cfg, student_config) == [key]
        with pytest.raises(ValueError, match="must equal the teacher's"):
            DistillTrainer(cfg)
    # Student-only settings may differ from the teacher's defaults.
    cfg = copy.deepcopy(student_config)
    cfg.student.dropout = 0.1
    cfg.train.epochs = 4
    assert student_teacher_config_mismatches(cfg, student_config) == []
    # A different dataset (other normalizer statistics and hash) is refused.
    other_store = tmp_path / "other.zarr"
    write_synthetic_store(other_store, np.random.default_rng(1))
    cfg = copy.deepcopy(student_config)
    cfg.data.zarr_path = str(other_store)
    with pytest.raises(ValueError, match="final Alg. 4, line 2"):
        DistillTrainer(cfg)
    cfg = copy.deepcopy(student_config)
    cfg.student.teacher_checkpoint = str(tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError):
        DistillTrainer(cfg)


def test_dataset_hash_mismatch_aborts(student_config, monkeypatch):
    import diff_dist.train as train_module

    real = train_module.build_manifest
    monkeypatch.setattr(
        train_module,
        "build_manifest",
        lambda path, device: {**real(path, device), "dataset_sha256": "changed"},
    )
    with pytest.raises(ValueError, match="Dataset hash"):
        DistillTrainer(student_config)


# ----- one update --------------------------------------------------------------------
def test_one_update_runs_seven_network_passes_on_one_conditioning(student_config):
    student_config.train.log_every_steps = 1
    trainer = DistillTrainer(student_config)
    counter: dict = {}
    conds: list = []
    count_forwards(trainer.net.unet, counter, "student", conds)
    count_forwards(trainer.target_net.unet, counter, "target", conds)
    count_forwards(trainer.teacher.unet, counter, "teacher", conds)
    crops: list = []
    original = trainer.teacher.conditioning

    def conditioning(images, agent_pos, train_mode, rng=None):
        cond = original(images, agent_pos, train_mode, rng)
        crops.append((train_mode, rng, cond))
        return cond

    trainer.teacher.conditioning = conditioning
    before = [p.detach().clone() for p in trainer.net.parameters()]
    teacher_before = [p.detach().clone() for p in trainer.teacher.parameters()]
    # Two updates: the learning rate of the very first one is 0 (linear warm-up).
    n_updates = 2
    trainer.steps_per_epoch = n_updates
    run_one_epoch(trainer)

    # Per update 2 teacher and 5 student U-Net passes (2 online: line 4 and the
    # single DSM pass; 3 target: lines 5-7), all on the one conditioning vector
    # that was computed once for that update.
    assert counter == {
        "teacher": 2 * n_updates,
        "student": 2 * n_updates,
        "target": 3 * n_updates,
    }
    assert len(crops) == n_updates
    passes_per_update = 7
    for update, (train_mode, rng, cond) in enumerate(crops):
        assert train_mode is True and rng is trainer.device_rng  # explicit random crop
        assert not cond.requires_grad  # frozen encoder, no gradient
        used = conds[update * passes_per_update : (update + 1) * passes_per_update]
        assert len(used) == passes_per_update and all(c is cond for c in used)
    assert not torch.equal(crops[0][2], crops[1][2])

    assert trainer.global_step == trainer.ema_step == n_updates
    changed = [not torch.equal(p, b) for p, b in zip(trainer.net.parameters(), before)]
    assert any(changed)
    for p, b in zip(trainer.teacher.parameters(), teacher_before):
        assert torch.equal(p, b)
    # mu = 0: the target is the current student; the EMA's first decay is 0.
    for target, online in zip(
        trainer.target_net.parameters(), trainer.net.parameters()
    ):
        assert torch.equal(target, online)
    for ema, online in zip(trainer.ema_net.parameters(), trainer.net.parameters()):
        assert torch.equal(ema, online)
    assert all(p.grad is None for p in trainer.target_net.parameters())
    assert all(p.grad is None for p in trainer.teacher.parameters())
    assert set(trainer.epoch_sums) == {
        "loss_ctm",
        "loss_dsm",
        "dsm_weight",
        "objective",
    }
    assert all(np.isfinite(v) for v in trainer.epoch_sums.values())
    extras = trainer.epoch_record_extras()
    assert extras["loss_ctm"] == trainer.epoch_sums["loss_ctm"] > 0
    assert extras["dsm_weight"] > 0
    # Step log: both losses, both last-layer gradient norms and w.
    lines = (trainer.output_dir / "step_metrics.jsonl").read_text().splitlines()
    assert len(lines) == n_updates
    logged = json.loads(lines[-1])
    assert {
        "loss_ctm",
        "loss_dsm",
        "dsm_weight",
        "ctm_last_layer_grad_norm",
        "dsm_last_layer_grad_norm",
        "step_discrepancy",
        "transported_discrepancy",
    } <= set(logged)
    assert logged["dsm_weight"] == pytest.approx(
        logged["ctm_last_layer_grad_norm"]
        / (logged["dsm_last_layer_grad_norm"] + 1e-8),
        rel=1e-4,
    )


def test_dropout_reaches_student_and_target_but_not_the_teacher(student_config):
    trainer = DistillTrainer(student_config)
    rates: dict[str, list] = {"student": [], "target": [], "teacher": [], "ema": []}
    for key, net in (
        ("student", trainer.net.unet),
        ("target", trainer.target_net.unet),
        ("teacher", trainer.teacher.unet),
        ("ema", trainer.ema_net.unet),
    ):
        for module in net.modules():
            if isinstance(module, ConditionalResidualBlock1D):
                module.register_forward_pre_hook(
                    lambda m, args, key=key: rates[key].append(args[2:])
                )
    trainer.steps_per_epoch = 1
    dropout_state = trainer.dropout_rng.get_state()
    run_one_epoch(trainer)
    blocks = 12
    assert len(rates["student"]) == 2 * blocks and len(rates["target"]) == 3 * blocks
    assert all(a == (DROPOUT, trainer.dropout_rng) for a in rates["student"])
    assert all(a == (DROPOUT, trainer.dropout_rng) for a in rates["target"])
    assert len(rates["teacher"]) == 2 * blocks
    assert all(a == (0.0, None) for a in rates["teacher"])
    assert not torch.equal(trainer.dropout_rng.get_state(), dropout_state)
    # Evaluation: the EMA student runs without dropout and draws no mask.
    dropout_state = trainer.dropout_rng.get_state()
    trainer.validate()
    assert rates["ema"] and all(a == (0.0, None) for a in rates["ema"])
    assert torch.equal(trainer.dropout_rng.get_state(), dropout_state)


def test_crop_follows_the_explicit_argument_not_the_module_mode(student_config):
    trainer = DistillTrainer(student_config)
    teacher = trainer.teacher
    gen = torch.Generator().manual_seed(0)
    images = torch.rand(3, 2, 3, 96, 96, generator=gen) * 2 - 1
    agent_pos = torch.rand(3, 2, 2, generator=gen)
    with torch.no_grad():
        centre_eval = teacher.conditioning(images, agent_pos, train_mode=False)
        random_eval = teacher.conditioning(
            images, agent_pos, True, torch.Generator().manual_seed(1)
        )
        teacher.train()  # module mode must not change which crop is taken
        centre_train = teacher.conditioning(images, agent_pos, train_mode=False)
        random_train = teacher.conditioning(
            images, agent_pos, True, torch.Generator().manual_seed(1)
        )
        other_crop = teacher.conditioning(
            images, agent_pos, True, torch.Generator().manual_seed(2)
        )
        teacher.eval()
    assert torch.equal(centre_eval, centre_train)
    assert torch.equal(random_eval, random_train)
    assert not torch.equal(centre_eval, random_eval)
    assert not torch.equal(random_eval, other_crop)


# ----- modes, validation, resume -----------------------------------------------------
def test_teacher_stays_frozen_in_eval_mode_after_validation_and_resume(student_config):
    trainer = DistillTrainer(student_config)
    trainer.steps_per_epoch = 2
    run_one_epoch(trainer)
    summary = trainer.validate()
    assert "mean_max_reward" in summary
    assert_frozen_eval(trainer.teacher, "teacher")
    assert_frozen_eval(trainer.teacher.encoder, "encoder")
    assert not trainer.teacher.training and not trainer.teacher.encoder.training
    stored = json.loads(
        (trainer.output_dir / "val" / "epoch_0001" / "eval.json").read_text()
    )
    assert stored["evaluation"]["sampler_kind"] == "student"
    assert stored["evaluation"]["nfe"] == 1 and stored["evaluation"]["weights"] == "ema"
    assert stored["evaluation"]["teacher_checkpoint"] == trainer.teacher_checkpoint

    checkpoint = trainer.save()
    resumed = DistillTrainer(copy.deepcopy(student_config))
    resumed.resume(checkpoint)
    assert_frozen_eval(resumed.teacher, "teacher")
    assert_frozen_eval(resumed.teacher.encoder, "encoder")
    assert not any(p.requires_grad for p in resumed.teacher.parameters())

    # The check itself fails loudly when the teacher leaves eval mode or thaws.
    resumed.teacher.encoder.train()
    with pytest.raises(RuntimeError, match="must stay frozen in eval mode"):
        assert_frozen_eval(resumed.teacher, "teacher")
    resumed.teacher.eval()
    next(resumed.teacher.unet.parameters()).requires_grad_(True)
    with pytest.raises(RuntimeError, match="trainable parameters"):
        resumed.validate()


def test_resumed_run_draws_the_same_masks_and_reaches_the_same_weights(student_config):
    first = DistillTrainer(student_config)
    run_one_epoch(first)
    checkpoint = first.save()
    dropout_state = first.dropout_rng.get_state().clone()
    device_state = first.device_rng.get_state().clone()
    run_one_epoch(first)  # the uninterrupted second epoch

    resumed = DistillTrainer(copy.deepcopy(student_config))
    resumed.resume(checkpoint)
    assert resumed.epoch == 1 and resumed.global_step == first.steps_per_epoch
    assert torch.equal(resumed.dropout_rng.get_state(), dropout_state)
    assert torch.equal(resumed.device_rng.get_state(), device_state)
    # The next mask drawn after the resume is the mask of the uninterrupted run.
    probe = torch.Generator()
    probe.set_state(dropout_state)
    resumed_probe = torch.Generator()
    resumed_probe.set_state(resumed.dropout_rng.get_state())
    assert torch.equal(
        torch.rand(4, 8, generator=probe), torch.rand(4, 8, generator=resumed_probe)
    )
    run_one_epoch(resumed)
    assert resumed.global_step == first.global_step
    for name, nets in (
        ("online", (resumed.net, first.net)),
        ("target", (resumed.target_net, first.target_net)),
        ("ema", (resumed.ema_net, first.ema_net)),
    ):
        for a, b in zip(nets[0].parameters(), nets[1].parameters()):
            assert torch.equal(a, b), name
    assert torch.equal(resumed.dropout_rng.get_state(), first.dropout_rng.get_state())
    assert resumed.epoch_sums == first.epoch_sums


def test_checkpoint_contents_and_resume_checks(student_config, teacher_run):
    trainer = DistillTrainer(student_config)
    trainer.steps_per_epoch = 1
    run_one_epoch(trainer)
    checkpoint = trainer.save()
    payload = load_checkpoint(checkpoint)
    assert payload["kind"] == "student"
    assert {
        "model",
        "target_model",
        "ema_model",
        "ema_step",
        "optimizer",
        "scheduler",
    } <= set(payload)
    assert set(payload["rng_states"]) >= {"shuffle", "worker", "device", "dropout"}
    assert payload["teacher_checkpoint"] == trainer.teacher_checkpoint
    assert payload["teacher_manifest"] == trainer.teacher_manifest
    assert payload["normalizers"] and payload["train_episode_ids"]
    assert not any("trunk" in key for key in payload["model"])
    check_teacher_reference(payload, trainer.teacher_checkpoint["sha256"])
    with pytest.raises(ValueError, match="distilled from a teacher"):
        check_teacher_reference(payload, "0" * 64)
    student, cfg = student_net_from_checkpoint(payload)
    for a, b in zip(student.parameters(), trainer.ema_net.parameters()):
        assert torch.equal(a, b)
    assert cfg == student_config

    # Resume refuses another experiment definition or another teacher.
    changed = DistillTrainer(copy.deepcopy(student_config))
    changed.cfg.student.dropout = 0.1
    with pytest.raises(ValueError, match=r"config\.student\.dropout"):
        changed.resume(checkpoint)
    other_teacher = DistillTrainer(copy.deepcopy(student_config))
    other_teacher.teacher_checkpoint = {
        **other_teacher.teacher_checkpoint,
        "sha256": "x",
    }
    with pytest.raises(ValueError, match=r"teacher_checkpoint\.sha256"):
        other_teacher.resume(checkpoint)
    # A teacher checkpoint is not a student checkpoint, and vice versa.
    _, teacher_checkpoint, _ = teacher_run
    with pytest.raises(ValueError, match="not a student checkpoint"):
        DistillTrainer(copy.deepcopy(student_config)).resume(teacher_checkpoint)
    with pytest.raises(ValueError, match="Expected a student checkpoint"):
        student_net_from_checkpoint(load_checkpoint(teacher_checkpoint))
    # The path of the teacher checkpoint is operational: only its hash must match.
    moved = copy.deepcopy(student_config)
    assert "student.teacher_checkpoint" in DistillTrainer.resume_operational_keys
    resumed = DistillTrainer(moved)
    resumed.resume(checkpoint)
    assert resumed.epoch == 1


def test_non_finite_loss_aborts_before_the_optimizer_step(student_config, monkeypatch):
    trainer = DistillTrainer(student_config)
    with torch.no_grad():
        trainer.teacher.unet.last_layer_weight.fill_(float("nan"))
    before = [p.detach().clone() for p in trainer.net.parameters()]
    with pytest.raises(RuntimeError, match="Non-finite loss or gradient"):
        run_one_epoch(trainer)
    for p, b in zip(trainer.net.parameters(), before):
        assert torch.equal(p, b)
    assert trainer.global_step == 0


def test_fit_validates_selects_and_evaluates_the_student(student_config, teacher_run):
    _, teacher_checkpoint, _ = teacher_run
    trainer = DistillTrainer(student_config)
    trainer.steps_per_epoch = 2
    warm = trainer.validate_warm_start()  # exploratory epoch 0, not selectable
    assert trainer.best_epoch is None and "mean_max_reward" in warm
    trainer.fit()
    assert trainer.epoch == 2 and trainer.best_epoch == 2
    metrics = [
        json.loads(line)
        for line in (trainer.output_dir / "metrics.jsonl").read_text().splitlines()
    ]
    assert metrics[0]["epoch"] == 0 and metrics[0]["exploratory"]
    epoch0 = json.loads(
        (trainer.output_dir / "val" / "epoch_0000" / "eval.json").read_text()
    )
    assert epoch0["evaluation"]["exploratory_warm_start"]
    assert epoch0["checkpoint_path"] is None
    assert [m["epoch"] for m in metrics[1:]] == [1, 2]
    assert {"loss_ctm", "loss_dsm", "dsm_weight", "train_loss"} <= set(metrics[1])
    assert "val" in metrics[2] and "val" not in metrics[1]
    best = trainer.output_dir / "checkpoints" / "best.pt"
    assert load_checkpoint(best)["epoch"] == 2
    with pytest.raises(ValueError, match="before any update"):
        trainer.validate_warm_start()

    # M-Alg. 8 on a student checkpoint through the evaluation entry point.
    summary = run_evaluation(
        teacher_checkpoint,
        "val",
        trainer.output_dir / "eval_student",
        "cpu",
        student_checkpoint_path=best,
    )
    stored = json.loads((trainer.output_dir / "eval_student" / "eval.json").read_text())
    assert stored["evaluation"]["sampler_kind"] == "student"
    assert stored["evaluation"]["nfe"] == 1
    assert stored["checkpoint_path"] == str(best)
    assert stored["evaluation"]["teacher_checkpoint"]["sha256"] == (
        trainer.teacher_checkpoint["sha256"]
    )
    # Same weights, seeds and noise as the trainer's own validation at epoch 2.
    in_training = json.loads(
        (trainer.output_dir / "val" / "epoch_0002" / "eval.json").read_text()
    )
    assert summary["mean_max_reward"] == pytest.approx(
        in_training["summary"]["mean_max_reward"], abs=1e-9
    )
    # The Euler arms use the same entry point on the teacher checkpoint.
    run_evaluation(
        teacher_checkpoint,
        "val",
        trainer.output_dir / "eval_euler",
        "cpu",
        num_steps=4,
        sampler_kind="euler",
    )
    euler = json.loads((trainer.output_dir / "eval_euler" / "eval.json").read_text())
    assert euler["evaluation"]["sampler_kind"] == "euler"
    assert euler["evaluation"]["nfe"] == 4
    with pytest.raises(ValueError, match="needs --student-checkpoint"):
        run_evaluation(
            teacher_checkpoint,
            "val",
            trainer.output_dir / "x",
            "cpu",
            sampler_kind="student",
        )


SMOKE_UPDATES = 40
SMOKE_EVAL_DRAWS = 8


def test_consistency_loss_is_finite_and_decreases_on_a_fixed_batch(student_config):
    """Final Sec. 10, step 1: a few updates at tiny widths on one fixed batch."""
    student_config.optim.warmup_steps = 0
    student_config.train.epochs = 2000  # keeps the cosine schedule near its peak
    student_config.train.validate_every_epochs = 2000
    trainer = DistillTrainer(student_config)
    batch = next(iter(trainer.loader))
    actions = batch["action"]
    with torch.no_grad():
        cond = trainer.teacher.conditioning(
            batch["image"], batch["agent_pos"], True, torch.Generator().manual_seed(0)
        )

    def fixed_loss() -> float:
        """Mean L_CTM over fixed draws of times, noise and dropout masks."""
        saved = (trainer.device_rng.get_state(), trainer.dropout_rng.get_state())
        values = []
        for draw in range(SMOKE_EVAL_DRAWS):
            trainer.device_rng.manual_seed(1000 + draw)
            trainer.dropout_rng.manual_seed(2000 + draw)
            with torch.no_grad():
                values.append(trainer.losses(actions, cond).loss_ctm.item())
        trainer.device_rng.set_state(saved[0])
        trainer.dropout_rng.set_state(saved[1])
        return float(np.mean(values))

    initial = fixed_loss()
    for _ in range(SMOKE_UPDATES):
        stats = trainer.update(actions, cond)
        assert np.isfinite(stats["loss_ctm"]) and np.isfinite(stats["loss_dsm"])
        assert np.isfinite(stats["grad_norm"]) and stats["dsm_weight"] > 0
    final = fixed_loss()
    assert np.isfinite(initial) and np.isfinite(final)
    assert final < 0.95 * initial, (initial, final)


def test_teacher_checkpoint_from_before_the_final_stage_still_resumes(teacher_run):
    """A stored config without the final-stage keys compares equal to defaults."""
    teacher_cfg, checkpoint, _ = teacher_run
    payload = load_checkpoint(checkpoint)
    for section in ("student", "latency", "recovery"):
        del payload["config"][section]
    del payload["config"]["sampler"]["kind"]
    trainer = Trainer(copy.deepcopy(teacher_cfg))
    assert trainer.resume_mismatches(payload) == []
    changed = copy.deepcopy(teacher_cfg)
    changed.sampler.kind = "euler"
    assert Trainer(changed).resume_mismatches(payload) == ["config.sampler.kind"]
