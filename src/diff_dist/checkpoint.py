"""Checkpoint I/O and the run manifest (spec Sec. 4, "Checkpoint contents").

Checkpoints contain only tensors and plain Python containers so they load with
``torch.load(weights_only=True)`` on any device.
"""

from __future__ import annotations

import logging
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
import pygame
import pymunk
import shapely
import torch
import zarr

from diff_dist.config import Config, from_dict
from diff_dist.data.download import (
    ZIP_SHA256_SIDECAR,
    sha256_of_directory,
    sha256_of_file,
)
from diff_dist.data.normalizer import LinearNormalizer, normalizers_from_dict
from diff_dist.envs.pusht import UPSTREAM_COMMIT
from diff_dist.policy import Policy, StudentNet, TeacherNet

logger = logging.getLogger(__name__)

CHECKPOINT_FORMAT_VERSION = 1
LOCKFILE_NAME = "uv.lock"
# Value of the "kind" entry of a student checkpoint (final Sec. 3.4); teacher
# checkpoints written before the final stage carry no "kind" entry.
STUDENT_CHECKPOINT_KIND = "student"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def git_hash() -> str | None:
    """Current HEAD hash (with ``-dirty`` if the tree has changes), or None."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root(),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root(),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        logger.warning("Could not determine git hash: %s", error)
        return None
    return head + ("-dirty" if status.strip() else "")


def build_manifest(zarr_path: str | Path, device: str) -> dict[str, Any]:
    """Provenance record stored in checkpoints and ``eval.json``."""
    zarr_path = Path(zarr_path)
    lockfile = repo_root() / LOCKFILE_NAME
    sidecar = zarr_path.parent.parent / ZIP_SHA256_SIDECAR
    return {
        "git_hash": git_hash(),
        "vendored_env_commit": UPSTREAM_COMMIT,
        "dataset_path": str(zarr_path),
        "dataset_sha256": (
            sha256_of_directory(zarr_path) if zarr_path.is_dir() else None
        ),
        "dataset_zip_sha256": (
            sidecar.read_text().split()[0] if sidecar.is_file() else None
        ),
        "lockfile_sha256": sha256_of_file(lockfile) if lockfile.is_file() else None,
        "python": sys.version,
        "platform": platform.platform(),
        "device": device,
        "versions": {
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "zarr": zarr.__version__,
            "pymunk": pymunk.version,
            "pygame": pygame.version.ver,
            "shapely": shapely.__version__,
            "gymnasium": gymnasium.__version__,
        },
    }


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format_version": CHECKPOINT_FORMAT_VERSION, **payload}
    torch.save(payload, path)
    logger.info("Saved checkpoint %s", path)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load onto CPU regardless of the device the checkpoint was written on."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    version = payload.get("format_version")
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint format {version} in {path}")
    return payload


def is_student_checkpoint(payload: dict[str, Any]) -> bool:
    return payload.get("kind") == STUDENT_CHECKPOINT_KIND


def teacher_net_from_checkpoint(
    payload: dict[str, Any], use_ema: bool = True
) -> tuple[TeacherNet, Config, dict[str, LinearNormalizer]]:
    """Rebuild the teacher network (on the CPU) from a teacher checkpoint."""
    if is_student_checkpoint(payload):
        raise ValueError("Expected a teacher checkpoint, got a student checkpoint")
    cfg = from_dict(Config, payload["config"])
    # Module construction draws from torch's CPU default generator; seed a forked
    # copy of it only (torch.manual_seed would also seed every accelerator).
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(cfg.train.seed)
        net = TeacherNet(cfg)
    net.load_state_dict(payload["ema_model" if use_ema else "model"])
    normalizers = normalizers_from_dict(payload["normalizers"])
    return net, cfg, normalizers


def policy_from_checkpoint(
    payload: dict[str, Any],
    device: str,
    num_steps: int | None = None,
    clip_denoised: bool | None = None,
    use_ema: bool = True,
    sampler_kind: str | None = None,
) -> tuple[Policy, Config, dict[str, LinearNormalizer]]:
    """Rebuild the network from the stored config and weights and wrap it as a policy."""
    net, cfg, normalizers = teacher_net_from_checkpoint(payload, use_ema)
    policy = Policy(
        net,
        normalizers,
        cfg,
        device,
        num_steps=num_steps,
        clip_denoised=clip_denoised,
        sampler_kind=sampler_kind,
    )
    return policy, cfg, normalizers


def student_net_from_checkpoint(
    payload: dict[str, Any], use_ema: bool = True
) -> tuple[StudentNet, Config]:
    """Rebuild the student network (on the CPU) from a student checkpoint.

    ``use_ema`` selects the evaluation-EMA weights (M-Sec. 7.2 fixes EMA weights
    for teacher and student alike) instead of the online weights.
    """
    if not is_student_checkpoint(payload):
        raise ValueError("Expected a student checkpoint (kind='student')")
    cfg = from_dict(Config, payload["config"])
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(cfg.train.seed)
        net = StudentNet(cfg)
    net.load_state_dict(payload["ema_model" if use_ema else "model"])
    return net, cfg


def check_teacher_reference(
    student_payload: dict[str, Any], teacher_sha256: str
) -> None:
    """Fail unless ``teacher_sha256`` is the teacher the student was distilled from."""
    recorded = student_payload["teacher_checkpoint"]["sha256"]
    if recorded != teacher_sha256:
        raise ValueError(
            "The student checkpoint was distilled from a teacher checkpoint with "
            f"SHA-256 {recorded}, but the supplied teacher checkpoint has "
            f"{teacher_sha256}"
        )
