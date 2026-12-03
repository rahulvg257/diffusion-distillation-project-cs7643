"""TrainTeacher (Alg. 4): EDM denoising objective with AdamW, cosine schedule,
EMA weights, periodic checkpoints and validation rollouts for checkpoint selection.

CLI: ``python -m diff_dist.train --config configs/teacher_pusht.yaml
[--override train.epochs=10 ...] [--resume CKPT]``.
"""

from __future__ import annotations

import argparse
import copy
import filecmp
import json
import logging
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from diff_dist.checkpoint import build_manifest, load_checkpoint, save_checkpoint
from diff_dist.config import (
    Config,
    apply_overrides,
    flatten_config,
    from_dict,
    load_config,
    resolve_device,
    to_dict,
)
from diff_dist.data.normalizer import normalizers_from_dict, normalizers_to_dict
from diff_dist.data.pusht_dataset import (
    PushTWindowDataset,
    check_image_size,
    fit_normalizers,
    load_replay_buffer,
    split_episodes,
)
from diff_dist.evaluate import evaluate_policy, seed_list, write_eval_json
from diff_dist.logging_utils import setup_logging
from diff_dist.models.edm import ema_decay, ema_update, edm_loss, sample_sigmas
from diff_dist.policy import Policy, TeacherNet

logger = logging.getLogger(__name__)

CHECKPOINT_DIR = "checkpoints"
LATEST_CHECKPOINT = "latest.pt"
BEST_CHECKPOINT = "best.pt"
METRICS_FILE = "metrics.jsonl"
SELECTION_FILE = "selection.json"
SELECTION_METRIC = "mean_max_reward"
COSINE_NUM_CYCLES = 0.5
# Config keys that may differ between a checkpoint and the run resuming it. Every
# other key defines the experiment (data, model, loss, schedule, selection rule).
RESUME_OPERATIONAL_KEYS = frozenset(
    {
        "train.device",
        "data.num_workers",
        "data.pin_memory",
        "data.persistent_workers",
        "train.output_dir",
        "train.log_every_steps",
        "train.checkpoint_every_epochs",
    }
)
RESUME_MANIFEST_KEYS = ("dataset_sha256", "dataset_zip_sha256")


def cosine_with_warmup(step: int, warmup_steps: int, total_steps: int) -> float:
    """LR multiplier of diffusers' ``get_cosine_schedule_with_warmup`` (DP)."""
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return max(
        0.0, 0.5 * (1.0 + math.cos(math.pi * COSINE_NUM_CYCLES * 2.0 * progress))
    )


def count_parameters(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def append_metrics(path: Path, record: dict[str, Any]) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")


class Trainer:
    """Owns the model, EMA copy, optimizer, rng streams and checkpoint bookkeeping.

    The distillation trainer (final Alg. 4, ``diff_dist.distill``) subclasses this
    and replaces the network construction, the update and the validation policy;
    data, loader, schedule, checkpoint, resume and selection code are shared.
    """

    # Config keys that may differ between a checkpoint and the run resuming it.
    resume_operational_keys = RESUME_OPERATIONAL_KEYS

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.train.device)
        self.output_dir = Path(cfg.train.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Device: %s", self.device)

        self.build_data()
        self.build_networks()
        self.build_optimization()
        self.epoch = 0
        self.global_step = 0
        self.ema_step = 0
        self.best_selection: float | None = None
        self.best_epoch: int | None = None
        # Absolute path of the epoch checkpoint that was marked best, and the
        # selection record written to selection.json; both travel with checkpoints.
        self.best_checkpoint_path: str | None = None
        self.selection: dict[str, Any] | None = None
        self.manifest = build_manifest(cfg.data.zarr_path, self.device)
        # Provenance: the manifest of the run that started training is propagated
        # unchanged through resumes; parent_checkpoint records what was resumed.
        self.original_manifest = self.manifest
        self.parent_checkpoint: str | None = None
        logger.info("Manifest: %s", json.dumps(self.manifest))

    def build_data(self) -> None:
        """Load the replay buffer, split episodes, fit normalizers, build windows."""
        cfg = self.cfg
        buffer = load_replay_buffer(cfg.data.zarr_path)
        check_image_size(buffer, cfg.data.image_size)
        self.train_ids, self.val_ids = split_episodes(
            buffer.n_episodes,
            cfg.data.val_fraction,
            cfg.data.split_seed,
            cfg.data.max_train_episodes,
        )
        self.normalizers = fit_normalizers(buffer, self.train_ids)
        self.dataset = PushTWindowDataset(
            buffer,
            self.train_ids,
            self.normalizers,
            cfg.data.obs_horizon,
            cfg.data.pred_horizon,
            cfg.data.action_horizon,
        )
        logger.info(
            "Split: %d train / %d val episodes; %d training windows",
            len(self.train_ids),
            len(self.val_ids),
            len(self.dataset),
        )

    def build_networks(self) -> None:
        """Construct the trained network ``self.net`` and its EMA copy."""
        cfg = self.cfg
        # nn.Module initialisation draws from torch's CPU default generator; seed
        # a forked copy of it only (torch.manual_seed would also seed every
        # accelerator, which fork_rng(devices=[]) does not restore).
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(cfg.train.seed)
            self.net = TeacherNet(cfg)
        self.net = self.net.to(self.device)
        self.ema_net = copy.deepcopy(self.net).requires_grad_(False).eval()
        logger.info(
            "Parameters: encoder %d, unet %d, total %d",
            count_parameters(self.net.encoder),
            count_parameters(self.net.unet),
            count_parameters(self.net),
        )

    def build_optimization(self) -> None:
        """Rng streams, data loader, AdamW and the cosine schedule with warm-up."""
        cfg = self.cfg
        # Separate streams: the sampler permutation must not depend on how many
        # loader iterators were created (each draws a worker base seed).
        self.shuffle_rng = torch.Generator().manual_seed(cfg.train.seed)
        self.worker_rng = torch.Generator().manual_seed(cfg.train.seed)
        self.device_rng = torch.Generator(device=self.device).manual_seed(
            cfg.train.seed
        )
        self.loader = DataLoader(
            self.dataset,
            batch_size=cfg.train.batch_size,
            sampler=RandomSampler(self.dataset, generator=self.shuffle_rng),
            generator=self.worker_rng,
            num_workers=cfg.data.num_workers,
            persistent_workers=cfg.data.persistent_workers,
            pin_memory=cfg.data.pin_memory,
            drop_last=False,
        )
        self.steps_per_epoch = len(self.loader)
        if cfg.train.max_steps_per_epoch is not None:
            self.steps_per_epoch = min(
                self.steps_per_epoch, cfg.train.max_steps_per_epoch
            )
        total_steps = cfg.train.epochs * self.steps_per_epoch
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=cfg.optim.lr,
            weight_decay=cfg.optim.weight_decay,
            betas=cfg.optim.betas,
            eps=cfg.optim.eps,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda step: cosine_with_warmup(step, cfg.optim.warmup_steps, total_steps),
        )

    # ----- checkpointing -------------------------------------------------------
    def checkpoint_payload(self) -> dict[str, Any]:
        return {
            "model": self.net.state_dict(),
            "ema_model": self.ema_net.state_dict(),
            "ema_step": self.ema_step,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "epoch": self.epoch,
            "global_step": self.global_step,
            "normalizers": normalizers_to_dict(self.normalizers),
            "train_episode_ids": self.train_ids.tolist(),
            "val_episode_ids": self.val_ids.tolist(),
            "rng_states": {
                "torch_cpu": torch.get_rng_state(),
                "shuffle": self.shuffle_rng.get_state(),
                "worker": self.worker_rng.get_state(),
                "device": self.device_rng.get_state(),
                "device_type": torch.device(self.device).type,
            },
            "best_selection": self.best_selection,
            "best_epoch": self.best_epoch,
            "best_checkpoint_path": self.best_checkpoint_path,
            "selection": self.selection,
            "config": to_dict(self.cfg),
            "manifest": self.manifest,
            "original_manifest": self.original_manifest,
            "parent_checkpoint": self.parent_checkpoint,
        }

    def checkpoint_file(self, epoch: int) -> Path:
        return self.output_dir / CHECKPOINT_DIR / f"epoch_{epoch:04d}.pt"

    def save(self) -> Path:
        path = self.checkpoint_file(self.epoch)
        payload = self.checkpoint_payload()
        save_checkpoint(path, payload)
        shutil.copyfile(path, path.parent / LATEST_CHECKPOINT)
        return path

    def resume_mismatches(self, payload: dict[str, Any]) -> list[str]:
        """Dotted key paths on which the checkpoint and this run disagree.

        Dataset hashes, both split lists and every config key outside
        :data:`RESUME_OPERATIONAL_KEYS` must match, so that resumed weights are
        never trained under a different experiment definition.
        """
        mismatches: list[str] = []
        for key in RESUME_MANIFEST_KEYS:
            if payload["manifest"].get(key) != self.manifest.get(key):
                mismatches.append(f"manifest.{key}")
        if payload["train_episode_ids"] != self.train_ids.tolist():
            mismatches.append("train_episode_ids")
        if payload["val_episode_ids"] != self.val_ids.tolist():
            mismatches.append("val_episode_ids")
        # Keys added to the config after the checkpoint was written take their
        # defaults, so a checkpoint from before the final stage still resumes.
        saved = flatten_config(to_dict(from_dict(Config, payload["config"])))
        current = flatten_config(to_dict(self.cfg))
        for key in sorted(set(saved) | set(current)):
            if key in self.resume_operational_keys:
                continue
            if saved.get(key) != current.get(key):
                mismatches.append(f"config.{key}")
        return mismatches

    def resume(self, path: Path) -> None:
        payload = load_checkpoint(path)
        mismatches = self.resume_mismatches(payload)
        if mismatches:
            raise ValueError(
                f"Cannot resume from {path}: checkpoint and current run differ on "
                f"{mismatches}"
            )
        self.parent_checkpoint = str(path)
        self.original_manifest = payload["original_manifest"]
        self.net.load_state_dict(payload["model"])
        self.ema_net.load_state_dict(payload["ema_model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        self.normalizers = normalizers_from_dict(payload["normalizers"])
        self.dataset.normalizers = self.normalizers
        self.epoch = payload["epoch"]
        self.global_step = payload["global_step"]
        self.ema_step = payload["ema_step"]
        self.best_selection = payload["best_selection"]
        self.best_epoch = payload["best_epoch"]
        self.best_checkpoint_path = payload["best_checkpoint_path"]
        self.selection = payload["selection"]
        self.carry_best_checkpoint()
        rng = payload["rng_states"]
        torch.set_rng_state(rng["torch_cpu"])
        self.shuffle_rng.set_state(rng["shuffle"])
        self.worker_rng.set_state(rng["worker"])
        if rng["device_type"] == torch.device(self.device).type:
            self.device_rng.set_state(rng["device"])
        else:
            logger.warning(
                "Checkpoint device rng (%s) cannot be restored on %s; reseeding",
                rng["device_type"],
                self.device,
            )
        self.restore_extra_state(payload)
        logger.info(
            "Resumed from %s at epoch %d, step %d", path, self.epoch, self.global_step
        )

    def restore_extra_state(self, payload: dict[str, Any]) -> None:
        """Hook for subclasses that checkpoint more than the base trainer."""

    def epoch_record_extras(self) -> dict[str, Any]:
        """Hook: extra per-epoch entries for ``metrics.jsonl`` (none for the teacher)."""
        return {}

    def write_selection(self) -> None:
        with (self.output_dir / SELECTION_FILE).open("w") as handle:
            json.dump(self.selection, handle, indent=2)

    def verify_best_artifact(self, source: Path) -> None:
        """Check that the referenced file really is the recorded best checkpoint."""
        payload = load_checkpoint(source)
        problems: list[str] = []
        if payload["epoch"] != self.best_epoch:
            problems.append(
                f"file epoch {payload['epoch']} != recorded best epoch {self.best_epoch}"
            )
        stored = payload["selection"]
        expected = (self.selection["best_epoch"], self.selection["best_value"])
        if stored is None or (stored["best_epoch"], stored["best_value"]) != expected:
            problems.append(
                f"file selection {stored} != recorded selection "
                f"(best_epoch, best_value)={expected}"
            )
        if problems:
            raise ValueError(
                f"Recorded best checkpoint {source} does not match the selection "
                f"record: {problems}"
            )

    def carry_best_checkpoint(self) -> None:
        """Make the recorded best checkpoint available in this run's output_dir.

        ``best_checkpoint_path`` always references an immutable epoch-specific
        file. Only when that file lies outside this run's checkpoint directory
        (the resumed run writes elsewhere than the run that selected the best
        epoch) is it copied to ``checkpoints/epoch_<best>.pt`` here -- an existing
        destination must be byte-identical -- and the reference moved to the copy.
        In both cases ``best.pt`` and ``selection.json`` are then rewritten from the
        referenced epoch file and the restored selection record, so that resuming
        an earlier checkpoint in place never leaves them describing a later winner
        of the previous continuation.
        """
        if self.best_epoch is None:
            return
        if self.best_checkpoint_path is None or self.selection is None:
            raise ValueError(
                f"Checkpoint records best epoch {self.best_epoch} without a best "
                "checkpoint path or selection record"
            )
        source = Path(self.best_checkpoint_path)
        if not source.is_file():
            raise ValueError(f"Recorded best checkpoint is missing: {source}")
        self.verify_best_artifact(source)
        ckpt_dir = (self.output_dir / CHECKPOINT_DIR).resolve()
        if source.resolve().parent == ckpt_dir:
            artifact = source
            origin = "already in this run's checkpoint directory"
        else:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            artifact = ckpt_dir / self.checkpoint_file(self.best_epoch).name
            if artifact.exists():
                if not filecmp.cmp(source, artifact, shallow=False):
                    raise ValueError(
                        f"Cannot carry best checkpoint {source}: {artifact} already "
                        "exists with different contents"
                    )
            else:
                shutil.copyfile(source, artifact)
            origin = f"copied from {source}"
        self.best_checkpoint_path = str(artifact)
        self.selection = {**self.selection, "checkpoint": str(artifact)}
        shutil.copyfile(artifact, ckpt_dir / BEST_CHECKPOINT)
        self.write_selection()
        logger.info(
            "Best checkpoint (epoch %d) is %s (%s); refreshed %s and %s",
            self.best_epoch,
            artifact,
            origin,
            BEST_CHECKPOINT,
            SELECTION_FILE,
        )

    # ----- training -------------------------------------------------------------
    def train_epoch(self) -> float:
        cfg = self.cfg
        self.net.train()
        losses: list[float] = []
        start = time.time()
        for batch_idx, batch in enumerate(self.loader):
            if batch_idx >= self.steps_per_epoch:
                break
            images = batch["image"].to(self.device, non_blocking=True)
            agent_pos = batch["agent_pos"].to(self.device, non_blocking=True)
            actions = batch["action"].to(self.device, non_blocking=True)
            batch_size = actions.shape[0]

            cond = self.net.conditioning(
                images, agent_pos, train_mode=True, rng=self.device_rng
            )
            sigma = sample_sigmas(batch_size, cfg.edm, self.device_rng, self.device)
            noise = torch.randn(
                actions.shape, generator=self.device_rng, device=self.device
            )
            noisy = actions + sigma[:, None, None] * noise
            prediction = self.net.denoiser(noisy, sigma, cond)
            loss = edm_loss(prediction, actions, sigma, cfg.edm.sigma_data, cfg.loss)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            decay = ema_decay(self.ema_step, cfg.ema)
            ema_update(self.ema_net, self.net, decay)
            self.ema_step += 1
            self.global_step += 1

            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise RuntimeError(
                    f"Non-finite loss {loss_value} at step {self.global_step}"
                )
            losses.append(loss_value)
            if self.global_step % cfg.train.log_every_steps == 0:
                logger.info(
                    "epoch %d step %d loss %.5f lr %.2e ema_decay %.4f (%.2f s/step)",
                    self.epoch,
                    self.global_step,
                    loss_value,
                    self.scheduler.get_last_lr()[0],
                    decay,
                    (time.time() - start) / (batch_idx + 1),
                )
        return float(np.mean(losses))

    def validate(self) -> dict[str, Any]:
        """Alg. 7 on the validation seeds with the EMA weights; records selection."""
        cfg = self.cfg
        policy = Policy(self.ema_net, self.normalizers, cfg, self.device)
        seeds = seed_list(cfg, "val")
        records, summary = evaluate_policy(policy.act, seeds, cfg, self.device)
        val_dir = self.output_dir / "val" / f"epoch_{self.epoch:04d}"
        evaluation = {
            "seed_set": "val",
            "seeds": seeds,
            "num_steps": policy.num_steps,
            "clip_denoised": policy.clip_denoised,
            "max_steps": cfg.eval.max_steps,
            "device": self.device,
            "weights": "ema",
            "checkpoint_epoch": self.epoch,
        }
        write_eval_json(
            val_dir,
            cfg,
            str(self.checkpoint_file(self.epoch)),
            self.manifest,
            evaluation,
            records,
            summary,
        )
        self.net.train()
        return summary

    def record_selection(self, summary: dict[str, Any]) -> bool:
        """Update the running best (ties go to the later epoch); True if this epoch wins."""
        score = summary[SELECTION_METRIC]
        if self.best_selection is not None and score < self.best_selection:
            return False
        self.best_selection = score
        self.best_epoch = self.epoch
        # The epoch file is saved right after this, so the checkpoint it produces
        # already carries its own selection outcome.
        self.best_checkpoint_path = str(self.checkpoint_file(self.epoch).resolve())
        self.selection = {
            "metric": SELECTION_METRIC,
            "best_value": score,
            "best_epoch": self.epoch,
            "checkpoint": self.best_checkpoint_path,
        }
        return True

    def mark_best(self, checkpoint_path: Path) -> None:
        """Copy the just-saved best checkpoint to best.pt and write selection.json."""
        if (
            self.best_epoch != self.epoch
            or str(checkpoint_path.resolve()) != self.best_checkpoint_path
        ):
            raise ValueError(
                f"mark_best called at epoch {self.epoch} with {checkpoint_path}, but "
                f"the recorded best is epoch {self.best_epoch} at "
                f"{self.best_checkpoint_path}"
            )
        shutil.copyfile(checkpoint_path, checkpoint_path.parent / BEST_CHECKPOINT)
        self.write_selection()
        logger.info(
            "New best checkpoint: epoch %d (%s=%.4f)",
            self.best_epoch,
            SELECTION_METRIC,
            self.best_selection,
        )

    def fit(self) -> None:
        cfg = self.cfg
        metrics_path = self.output_dir / METRICS_FILE
        while self.epoch < cfg.train.epochs:
            self.epoch += 1
            epoch_start = time.time()
            train_loss = self.train_epoch()
            logger.info(
                "epoch %d/%d train_loss %.5f (%.1f s)",
                self.epoch,
                cfg.train.epochs,
                train_loss,
                time.time() - epoch_start,
            )
            record: dict[str, Any] = {
                "epoch": self.epoch,
                "global_step": self.global_step,
                "train_loss": train_loss,
                "lr": self.scheduler.get_last_lr()[0],
                **self.epoch_record_extras(),
            }
            is_last = self.epoch == cfg.train.epochs
            # Validation keeps a fixed cadence (Sec. 7.2); the config guarantees the
            # final epoch lies on it. Checkpointing additionally covers the last epoch.
            do_validate = self.epoch % cfg.train.validate_every_epochs == 0
            do_checkpoint = (
                self.epoch % cfg.train.checkpoint_every_epochs == 0 or is_last
            )
            # Validate before saving so the checkpoint carries its own selection
            # outcome (a validated epoch is always checkpointed so best.pt exists).
            is_best = False
            if do_validate:
                summary = self.validate()
                record["val"] = summary
                is_best = self.record_selection(summary)
            if do_validate or do_checkpoint:
                checkpoint_path = self.save()
                if is_best:
                    self.mark_best(checkpoint_path)
            append_metrics(metrics_path, record)
        logger.info("Training finished; best epoch %s", self.best_epoch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--override", action="append", default=[], help="section.key=value (repeatable)"
    )
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()
    cfg = apply_overrides(load_config(args.config), args.override)
    setup_logging(Path(cfg.train.output_dir) / "train.log")
    logger.info("Resolved config: %s", json.dumps(to_dict(cfg)))
    trainer = Trainer(cfg)
    if args.resume is not None:
        trainer.resume(args.resume)
    trainer.fit()


if __name__ == "__main__":
    main()
