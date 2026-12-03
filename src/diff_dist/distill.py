"""TrainStudent (final Alg. 4): consistency distillation of the EDM teacher into a
one-step CTM student, reusing the teacher trainer's data pipeline, schedule,
checkpoint, resume, selection and logging code.

CLI: ``python -m diff_dist.distill --config configs/student_pusht.yaml
[--override train.epochs=2 ...] [--resume CKPT] [--validate-warm-start]``.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from diff_dist.checkpoint import (
    STUDENT_CHECKPOINT_KIND,
    is_student_checkpoint,
    load_checkpoint,
    teacher_net_from_checkpoint,
)
from diff_dist.config import (
    SAMPLER_STUDENT,
    Config,
    apply_overrides,
    flatten_config,
    load_config,
    to_dict,
)
from diff_dist.data.download import sha256_of_file
from diff_dist.data.normalizer import normalizers_from_dict, normalizers_to_dict
from diff_dist.evaluate import evaluate_policy, seed_list, write_eval_json
from diff_dist.logging_utils import setup_logging
from diff_dist.models.ctm import (
    StudentLossOutput,
    balanced_backward,
    distillation_levels,
    student_loss,
    update_target,
    warm_start,
)
from diff_dist.models.edm import clipped, ema_decay, ema_update, heun_step
from diff_dist.policy import Policy, StudentNet, TeacherNet
from diff_dist.train import (
    METRICS_FILE,
    RESUME_OPERATIONAL_KEYS,
    Trainer,
    append_metrics,
    count_parameters,
)

logger = logging.getLogger(__name__)

STEP_METRICS_FILE = "step_metrics.jsonl"
WARM_START_EPOCH = 0
# Final Alg. 4, line 3 (and line 2, "the teacher's data config"): config entries
# of the student run that must equal the teacher checkpoint's. Whole sections
# first, then single keys.
TEACHER_MATCH_SECTIONS = ("encoder", "unet", "edm", "loss")
TEACHER_MATCH_KEYS = (
    "data.obs_horizon",
    "data.pred_horizon",
    "data.action_horizon",
    "data.val_fraction",
    "data.split_seed",
    "data.max_train_episodes",
    "data.image_size",
    "data.crop_size",
    "sampler.clip_denoised",
)
# Index that separates the dropout stream from the other streams derived from
# ``train.seed`` (the teacher's shuffle/worker/device streams use the seed itself).
DROPOUT_STREAM_INDEX = 1


def student_teacher_config_mismatches(student: Config, teacher: Config) -> list[str]:
    """Dotted keys on which the student config contradicts the teacher's.

    Final Alg. 4, line 3: horizons, encoder, U-Net widths, EDM constants and
    ``sampler.clip_denoised`` must be equal. The split and image keys (line 2
    rebuilds the split "with the teacher's data config") and the distance
    (final Alg. 3 uses the teacher's distance and weight) are compared as well.
    """
    student_flat = flatten_config(to_dict(student))
    teacher_flat = flatten_config(to_dict(teacher))
    mismatches = []
    for key in sorted(student_flat):
        section = key.split(".", 1)[0]
        if section not in TEACHER_MATCH_SECTIONS and key not in TEACHER_MATCH_KEYS:
            continue
        if student_flat[key] != teacher_flat[key]:
            mismatches.append(key)
    return mismatches


def assert_frozen_eval(module: torch.nn.Module, name: str) -> None:
    """Fail unless ``module`` is entirely in eval mode with no trainable parameter."""
    training = [n or "<root>" for n, m in module.named_modules() if m.training]
    trainable = [n for n, p in module.named_parameters() if p.requires_grad]
    if training or trainable:
        raise RuntimeError(
            f"{name} must stay frozen in eval mode; modules in training mode: "
            f"{training[:5]}, trainable parameters: {trainable[:5]}"
        )


def derived_seed(seed: int, stream_index: int) -> int:
    """A 64-bit seed for stream ``stream_index`` derived from ``seed``."""
    state = np.random.SeedSequence([seed, stream_index]).generate_state(
        1, dtype=np.uint64
    )
    return int(state[0])


class DistillTrainer(Trainer):
    """Final Alg. 4: the student ``phi``, its target ``phi^-`` and evaluation EMA.

    ``self.net`` holds the online student, ``self.target_net`` the target network
    and ``self.ema_net`` the evaluation EMA; ``self.teacher`` is the frozen EMA
    teacher (encoder and denoiser) of the selected teacher checkpoint.
    """

    # The teacher checkpoint may move between machines; its SHA-256 is compared.
    resume_operational_keys = RESUME_OPERATIONAL_KEYS | {"student.teacher_checkpoint"}

    def __init__(self, cfg: Config) -> None:
        teacher_path = Path(cfg.student.teacher_checkpoint)
        if not teacher_path.is_file():
            raise FileNotFoundError(f"Teacher checkpoint not found: {teacher_path}")
        # Line 1: teacher weights (EMA), normalizer, split and resolved config.
        payload = load_checkpoint(teacher_path)
        self.teacher_checkpoint = {
            "path": str(teacher_path),
            "sha256": sha256_of_file(teacher_path),
        }
        teacher, teacher_cfg, _ = teacher_net_from_checkpoint(payload, use_ema=True)
        self.teacher: TeacherNet = teacher.requires_grad_(False).eval()
        self.teacher_cfg = teacher_cfg
        self.teacher_manifest = payload["manifest"]
        self.teacher_original_manifest = payload.get("original_manifest")
        self.teacher_epoch = payload["epoch"]
        self._teacher_data_record = {
            "train_episode_ids": payload["train_episode_ids"],
            "val_episode_ids": payload["val_episode_ids"],
            "normalizers": payload["normalizers"],
        }
        del payload  # Release the raw weights and optimizer state.
        # Line 3.
        mismatches = student_teacher_config_mismatches(cfg, teacher_cfg)
        if mismatches:
            raise ValueError(
                "The student config must equal the teacher's on "
                f"{mismatches} (final Alg. 4, line 3)"
            )
        super().__init__(cfg)
        self.check_dataset_hash()
        self.epoch_sums: dict[str, float] = {}
        logger.info(
            "Teacher checkpoint: %s (epoch %d)",
            json.dumps(self.teacher_checkpoint),
            self.teacher_epoch,
        )

    # ----- construction ---------------------------------------------------------
    def build_data(self) -> None:
        """Line 2: rebuild split and normalizer; abort unless they equal the teacher's."""
        super().build_data()
        record = self._teacher_data_record
        problems = []
        if record["train_episode_ids"] != self.train_ids.tolist():
            problems.append("train_episode_ids")
        if record["val_episode_ids"] != self.val_ids.tolist():
            problems.append("val_episode_ids")
        if record["normalizers"] != normalizers_to_dict(self.normalizers):
            problems.append("normalizers")
        if problems:
            raise ValueError(
                "The dataset rebuild disagrees with the teacher checkpoint on "
                f"{problems} (final Alg. 4, line 2)"
            )
        # The normalizer in use is the one read from the checkpoint.
        self.normalizers = normalizers_from_dict(record["normalizers"])
        self.dataset.normalizers = self.normalizers

    def check_dataset_hash(self) -> None:
        """Line 2: the dataset hash must equal the one in the teacher's manifest."""
        ours = self.manifest.get("dataset_sha256")
        theirs = self.teacher_manifest.get("dataset_sha256")
        if ours is None or ours != theirs:
            raise ValueError(
                f"Dataset hash {ours} differs from the teacher checkpoint's "
                f"{theirs} (final Alg. 4, line 2)"
            )

    def build_networks(self) -> None:
        """Line 4: warm-start ``phi`` from the teacher; ``phi^-`` and EMA start at ``phi``."""
        cfg = self.cfg
        # Every student tensor is overwritten by the warm start; seeding a forked
        # copy of the CPU default generator only keeps the global stream untouched.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(cfg.train.seed)
            student = StudentNet(cfg)
        check_rng = torch.Generator().manual_seed(cfg.train.seed)
        deviation = warm_start(
            student.unet, self.teacher.unet, cfg.data.pred_horizon, check_rng
        )
        logger.info(
            "Warm start: max |F_student - F_teacher| = %.3e on the identity check",
            deviation,
        )
        self.teacher = self.teacher.to(self.device)
        assert_frozen_eval(self.teacher, "teacher")
        self.net = student.to(self.device)
        self.target_net = copy.deepcopy(self.net).requires_grad_(False)
        self.ema_net = copy.deepcopy(self.net).requires_grad_(False).eval()
        self.levels = distillation_levels(cfg.student.n_levels, cfg.edm).to(
            device=self.device, dtype=torch.float32
        )
        logger.info(
            "Parameters: student unet %d (trainable), teacher %d (frozen)",
            count_parameters(self.net),
            count_parameters(self.teacher),
        )

    def build_optimization(self) -> None:
        super().build_optimization()
        # Dedicated, checkpointed generator of the dropout masks (final Sec. 3.3).
        self.dropout_rng = torch.Generator(device=self.device).manual_seed(
            derived_seed(self.cfg.train.seed, DROPOUT_STREAM_INDEX)
        )

    # ----- checkpointing --------------------------------------------------------
    def checkpoint_payload(self) -> dict[str, Any]:
        payload = super().checkpoint_payload()
        payload["kind"] = STUDENT_CHECKPOINT_KIND
        payload["target_model"] = self.target_net.state_dict()
        payload["rng_states"]["dropout"] = self.dropout_rng.get_state()
        payload["teacher_checkpoint"] = self.teacher_checkpoint
        payload["teacher_manifest"] = self.teacher_manifest
        payload["teacher_original_manifest"] = self.teacher_original_manifest
        payload["teacher_config"] = to_dict(self.teacher_cfg)
        return payload

    def resume_mismatches(self, payload: dict[str, Any]) -> list[str]:
        if not is_student_checkpoint(payload):
            return ["kind (not a student checkpoint)"]
        mismatches = super().resume_mismatches(payload)
        recorded = payload["teacher_checkpoint"]["sha256"]
        if recorded != self.teacher_checkpoint["sha256"]:
            mismatches.append("teacher_checkpoint.sha256")
        return mismatches

    def restore_extra_state(self, payload: dict[str, Any]) -> None:
        self.target_net.load_state_dict(payload["target_model"])
        rng = payload["rng_states"]
        if rng["device_type"] == torch.device(self.device).type:
            self.dropout_rng.set_state(rng["dropout"])
        else:
            logger.warning(
                "Checkpoint dropout rng (%s) cannot be restored on %s; reseeding",
                rng["device_type"],
                self.device,
            )
        assert_frozen_eval(self.teacher, "teacher")

    # ----- training -------------------------------------------------------------
    def losses(self, actions: torch.Tensor, cond: torch.Tensor) -> StudentLossOutput:
        """Final Alg. 3 for one minibatch: one forward computation of both losses.

        ``cond`` is the conditioning computed once for this update; every pass
        (teacher step, student, target) reuses it. Noise and times come from the
        training generator, dropout masks from the dedicated dropout generator.
        """
        cfg = self.cfg
        rate = cfg.student.dropout
        dropout_rng = self.dropout_rng

        def student_jump(
            x: torch.Tensor, t: torch.Tensor, s: torch.Tensor
        ) -> torch.Tensor:
            return self.net.jump(x, t, s, cond, rate, dropout_rng)

        def student_denoise(
            x: torch.Tensor, t: torch.Tensor, s: torch.Tensor
        ) -> torch.Tensor:
            return self.net.jump.denoise(x, t, s, cond, rate, dropout_rng)

        def target_jump(
            x: torch.Tensor, t: torch.Tensor, s: torch.Tensor
        ) -> torch.Tensor:
            return self.target_net.jump(x, t, s, cond, rate, dropout_rng)

        def teacher_denoise(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
            return self.teacher.denoiser(x, sigma, cond)

        # The sampling-time denoiser of the evaluated teacher (M-Sec. 3.3).
        sampling_denoiser = (
            clipped(teacher_denoise) if cfg.sampler.clip_denoised else teacher_denoise
        )

        def teacher_step(
            x: torch.Tensor, t: torch.Tensor, u: torch.Tensor
        ) -> torch.Tensor:
            return heun_step(sampling_denoiser, x, t, u)

        return student_loss(
            actions,
            student_jump,
            student_denoise,
            target_jump,
            teacher_step,
            self.levels,
            cfg.edm,
            cfg.loss,
            cfg.student,
            self.device_rng,
        )

    def update(self, actions: torch.Tensor, cond: torch.Tensor) -> dict[str, float]:
        """One student update (final Alg. 4, lines 8-12) for conditioning ``cond``.

        Computes the losses once, forms the balanced gradient of final Eq. 3,
        aborts on a non-finite loss or gradient, then steps the optimizer, the
        schedule, the target network and the evaluation EMA. Returns the logged
        scalars of this update.
        """
        cfg = self.cfg
        losses = self.losses(actions, cond)
        balance = balanced_backward(
            losses.loss_ctm,
            losses.loss_dsm,
            self.net,
            self.net.unet.last_layer_weight,
            cfg.student,
        )
        grad_norm = torch.stack(
            [p.grad.norm() for p in self.net.parameters() if p.grad is not None]
        ).norm()
        (
            loss_ctm,
            loss_dsm,
            step_discrepancy,
            weight,
            ctm_grad_norm,
            dsm_grad_norm,
            grad_norm_value,
        ) = torch.stack(
            [
                losses.loss_ctm.detach(),
                losses.loss_dsm.detach(),
                losses.step_discrepancy,
                balance.weight,
                balance.ctm_grad_norm,
                balance.dsm_grad_norm,
                grad_norm,
            ]
        ).tolist()
        # Line 10, checked before the step so that no non-finite update is applied.
        if not all(math.isfinite(v) for v in (loss_ctm, loss_dsm, grad_norm_value)):
            raise RuntimeError(
                f"Non-finite loss or gradient at step {self.global_step + 1}: "
                f"loss_ctm={loss_ctm}, loss_dsm={loss_dsm}, grad_norm={grad_norm_value}"
            )
        self.optimizer.step()
        self.scheduler.step()
        update_target(self.target_net, self.net, cfg.student.target_decay)
        decay = ema_decay(self.ema_step, cfg.ema)
        ema_update(self.ema_net, self.net, decay)
        self.ema_step += 1
        self.global_step += 1
        return {
            "loss_ctm": loss_ctm,
            "loss_dsm": loss_dsm,
            "dsm_weight": weight,
            "objective": (
                cfg.student.ctm_scale * loss_ctm
                + cfg.student.dsm_scale * weight * loss_dsm
            ),
            "ctm_last_layer_grad_norm": ctm_grad_norm,
            "dsm_last_layer_grad_norm": dsm_grad_norm,
            "grad_norm": grad_norm_value,
            "step_discrepancy": step_discrepancy,
            "transported_discrepancy": loss_ctm,
            "ema_decay": decay,
        }

    def train_epoch(self) -> float:
        """One pass over the training windows; returns the mean balanced objective."""
        cfg = self.cfg
        sums = {"loss_ctm": 0.0, "loss_dsm": 0.0, "dsm_weight": 0.0, "objective": 0.0}
        n_updates = 0
        start = time.time()
        if torch.device(self.device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        for batch_idx, batch in enumerate(self.loader):
            if batch_idx >= self.steps_per_epoch:
                break
            images = batch["image"].to(self.device, non_blocking=True)
            agent_pos = batch["agent_pos"].to(self.device, non_blocking=True)
            actions = batch["action"].to(self.device, non_blocking=True)
            # Line 7: frozen encoder, random crop chosen by the explicit argument
            # (the teacher's training-time crop), drawn once per update.
            with torch.no_grad():
                cond = self.teacher.conditioning(
                    images, agent_pos, train_mode=True, rng=self.device_rng
                )
            stats = self.update(actions, cond)
            for key in sums:
                sums[key] += stats[key]
            n_updates += 1
            if self.global_step % cfg.train.log_every_steps == 0:
                seconds_per_step = (time.time() - start) / (batch_idx + 1)
                self.log_step(stats, seconds_per_step)
        self.epoch_sums = {key: value / n_updates for key, value in sums.items()}
        return self.epoch_sums["objective"]

    def log_step(self, stats: dict[str, float], seconds_per_step: float) -> None:
        """Log both losses, both last-layer gradient norms, their ratio and ``w``."""
        ctm_norm = stats["ctm_last_layer_grad_norm"]
        dsm_norm = stats["dsm_last_layer_grad_norm"]
        unbalanced_ratio = dsm_norm / ctm_norm if ctm_norm > 0 else math.inf
        logger.info(
            "epoch %d step %d loss_ctm %.5e loss_dsm %.5e w %.4e "
            "|g_C[L]| %.4e |g_D[L]| %.4e |g_D[L]|/|g_C[L]| %.4e "
            "d(x_s^t,x_s^u) %.5e lr %.2e ema_decay %.4f (%.2f s/step)",
            self.epoch,
            self.global_step,
            stats["loss_ctm"],
            stats["loss_dsm"],
            stats["dsm_weight"],
            ctm_norm,
            dsm_norm,
            unbalanced_ratio,
            stats["step_discrepancy"],
            self.scheduler.get_last_lr()[0],
            stats["ema_decay"],
            seconds_per_step,
        )
        append_metrics(
            self.output_dir / STEP_METRICS_FILE,
            {
                "epoch": self.epoch,
                "global_step": self.global_step,
                "seconds_per_step": seconds_per_step,
                **stats,
            },
        )

    def epoch_record_extras(self) -> dict[str, Any]:
        """Epoch means of the two losses and of ``w`` (final Alg. 4, line 14)."""
        extras: dict[str, Any] = {
            "loss_ctm": self.epoch_sums["loss_ctm"],
            "loss_dsm": self.epoch_sums["loss_dsm"],
            "dsm_weight": self.epoch_sums["dsm_weight"],
        }
        if torch.device(self.device).type == "cuda":
            extras["peak_memory_bytes"] = torch.cuda.max_memory_allocated(self.device)
        return extras

    def validate(self) -> dict[str, Any]:
        """M-Alg. 8 on the validation seeds with the one-step student (EMA weights)."""
        cfg = self.cfg
        policy = Policy(
            self.teacher,
            self.normalizers,
            cfg,
            self.device,
            sampler_kind=SAMPLER_STUDENT,
            student=self.ema_net,
        )
        seeds = seed_list(cfg, "val")
        records, summary = evaluate_policy(policy.act, seeds, cfg, self.device)
        val_dir = self.output_dir / "val" / f"epoch_{self.epoch:04d}"
        evaluation = {
            "seed_set": "val",
            "seeds": seeds,
            "sampler_kind": policy.sampler_kind,
            "num_steps": policy.num_steps,
            "nfe": policy.nfe,
            "clip_denoised": policy.clip_denoised,
            "max_steps": cfg.eval.max_steps,
            "device": self.device,
            "weights": "ema",
            "checkpoint_epoch": self.epoch,
            "teacher_checkpoint": self.teacher_checkpoint,
            "exploratory_warm_start": self.epoch == WARM_START_EPOCH,
        }
        # No checkpoint file exists for the warm-started student of epoch 0.
        checkpoint_path = (
            None
            if self.epoch == WARM_START_EPOCH
            else str(self.checkpoint_file(self.epoch))
        )
        write_eval_json(
            val_dir,
            cfg,
            checkpoint_path,
            self.manifest,
            evaluation,
            records,
            summary,
        )
        assert_frozen_eval(self.teacher, "teacher")
        return summary

    def validate_warm_start(self) -> dict[str, Any]:
        """Exploratory epoch-0 validation of the warm-started student (final Sec. 10).

        Not a gate and not eligible for selection: the result is written to
        ``val/epoch_0000`` and ``metrics.jsonl`` and nothing else changes.
        """
        if self.epoch != WARM_START_EPOCH or self.global_step != 0:
            raise ValueError("The warm-start validation runs before any update")
        summary = self.validate()
        append_metrics(
            self.output_dir / METRICS_FILE,
            {
                "epoch": WARM_START_EPOCH,
                "global_step": 0,
                "val": summary,
                "exploratory": True,
            },
        )
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--override", action="append", default=[], help="section.key=value (repeatable)"
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--validate-warm-start",
        action="store_true",
        help="Exploratory validation of the warm-started student as epoch 0",
    )
    args = parser.parse_args()
    cfg = apply_overrides(load_config(args.config), args.override)
    setup_logging(Path(cfg.train.output_dir) / "distill.log")
    logger.info("Resolved config: %s", json.dumps(to_dict(cfg)))
    trainer = DistillTrainer(cfg)
    if args.resume is not None:
        if args.validate_warm_start:
            parser.error("--validate-warm-start cannot be combined with --resume")
        trainer.resume(args.resume)
    elif args.validate_warm_start:
        trainer.validate_warm_start()
    trainer.fit()


if __name__ == "__main__":
    main()
