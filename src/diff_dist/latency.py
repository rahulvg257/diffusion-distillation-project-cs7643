"""MeasureLatency (final Alg. 8): wall-clock cost of one planning call per arm.

The timed region is one ``PolicyPlan`` call, from observations on the host to the
plan on the host: host-to-device transfer of the two frames, the encoder, the
sampler, un-normalization and the copy of the plan back (the moment an action is
usable), at batch size 1 in fp32. The latency in control steps is
``L = ceil(median / control period)``. Measure on the GPU used for the study with
nothing else running on it.

CLI: ``python -m diff_dist.latency --config configs/recovery_pusht.yaml
--teacher-checkpoint PATH [--student-checkpoint PATH] --snapshots DIR
--arms T-H18 S-1 --output-dir DIR [--device DEV]``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from diff_dist.checkpoint import build_manifest, git_hash
from diff_dist.config import (
    ARM_SAMPLERS,
    ARM_STUDENT,
    ARM_TEACHER_REFERENCE,
    Config,
    apply_overrides,
    load_config,
    resolve_device,
    to_dict,
)
from diff_dist.data.download import sha256_of_file
from diff_dist.envs.pusht import PushTImageEnv
from diff_dist.logging_utils import setup_logging
from diff_dist.rollout import PlanFn

logger = logging.getLogger(__name__)

LATENCY_JSON_NAME = "latency.json"
P95_PERCENTILE = 95.0
# Final Alg. 8: a planning call is timed at batch size 1 in fp32.
MEASUREMENT_BATCH_SIZE = 1
MEASUREMENT_DTYPE = "float32"
# Entries a latency file must hold before a live study may use it.
REQUIRED_FILE_KEYS = (
    "teacher_checkpoint",
    "student_checkpoint",
    "snapshots",
    "hardware",
    "batch_size",
    "dtype",
    "arms",
)
REQUIRED_ARM_KEYS = (
    "median_s",
    "latency_steps",
    "control_period_s",
    "sampler_kind",
    "num_steps",
    "nfe",
)


def latency_steps(latency_s: float, control_period_s: float) -> int:
    """``L = ceil(tau / Delta t)``: control steps that elapse during one planning call.

    Both arguments are in seconds. Any positive latency gives ``L >= 1``, because
    a plan cannot be applied at the tick it was requested (final Sec. 5).
    """
    if latency_s < 0 or control_period_s <= 0:
        raise ValueError(
            f"Need latency >= 0 and control period > 0, got {latency_s}, "
            f"{control_period_s}"
        )
    return math.ceil(latency_s / control_period_s)


def check_control_period(control_period_s: float) -> None:
    """Fail unless ``control_period_s`` is the simulator's control period.

    The environment advances one control step per ``1 / render_fps`` seconds
    (10 Hz for Push-T); a different period would mis-convert seconds to steps.
    """
    env_period_s = 1.0 / PushTImageEnv.metadata["render_fps"]
    if not math.isclose(control_period_s, env_period_s, rel_tol=1e-9):
        raise ValueError(
            f"latency.control_period_s={control_period_s} s differs from the "
            f"environment's control period {env_period_s} s"
        )


def device_synchronizer(device: torch.device | str) -> Callable[[], None]:
    """Function that blocks until all queued work on ``device`` has finished."""
    device_type = torch.device(device).type
    if device_type == "cuda":
        return lambda: torch.cuda.synchronize(device)
    if device_type == "mps":
        return torch.mps.synchronize
    return lambda: None


def measure_latency(
    plan: PlanFn,
    histories: Sequence[Sequence[dict[str, np.ndarray]]],
    rng: torch.Generator,
    n_warmup: int,
    n_measure: int,
    control_period_s: float,
    synchronize: Callable[[], None],
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Final Alg. 8 for one arm: time ``n_measure`` planning calls after a warm-up.

    Every timed call is preceded by ``synchronize()``; the clock is read again
    only after ``plan`` has returned the plan as a host (NumPy) array, so the
    timed region ends after the copy to the host. The calls cycle through
    ``histories``. Times are in seconds.
    """
    if not histories:
        raise ValueError("Latency measurement needs at least one observation history")
    n_histories = len(histories)
    for i in range(n_warmup):
        plan(histories[i % n_histories], rng)
    samples = np.empty(n_measure, dtype=np.float64)
    for i in range(n_measure):
        history = histories[i % n_histories]
        synchronize()
        start = clock()
        result = plan(history, rng)
        if not isinstance(result, np.ndarray):
            raise TypeError(
                "The timed planning call must return the plan on the host as a "
                f"NumPy array, got {type(result)}"
            )
        samples[i] = clock() - start
    median = float(np.median(samples))
    return {
        "n_warmup": n_warmup,
        "n_measure": n_measure,
        "n_histories": n_histories,
        "median_s": median,
        "p95_s": float(np.percentile(samples, P95_PERCENTILE)),
        "mean_s": float(samples.mean()),
        "control_period_s": control_period_s,
        "latency_steps": latency_steps(median, control_period_s),
        "rounding_slack_s": (
            latency_steps(median, control_period_s) * control_period_s - median
        ),
        "samples_s": samples.tolist(),
    }


def hardware_record(device: str) -> dict[str, Any]:
    """Device name and thread settings reported with every latency measurement."""
    record: dict[str, Any] = {
        "device": device,
        "torch_num_threads": torch.get_num_threads(),
    }
    if torch.device(device).type == "cuda":
        record["cuda_device_name"] = torch.cuda.get_device_name(device)
    return record


def same_device(measured: dict[str, Any], study: dict[str, Any]) -> bool:
    """True if two :func:`hardware_record` s name the same kind of device.

    The device type (cuda / mps / cpu) must agree and, on CUDA, the device name.
    """
    if torch.device(measured["device"]).type != torch.device(study["device"]).type:
        return False
    return measured.get("cuda_device_name") == study.get("cuda_device_name")


def load_latency_file(latency_json: Path) -> dict[str, Any]:
    """Read a ``latency.json`` written by :func:`run_latency`."""
    with latency_json.open("r") as handle:
        return json.load(handle)


def select_latency_file(
    arm: str, files: Sequence[tuple[Path, dict[str, Any]]]
) -> tuple[Path, dict[str, Any]]:
    """The one latency file, among ``files``, that holds ``arm``'s measurement.

    ``files`` pairs each supplied path with its loaded content. Final Sec. 10
    measures the reference teacher before the student exists and the student
    after training, so a study may take each arm's ``L`` from a different file.
    An arm measured in no file is an error, and so is an arm measured in more
    than one: the study refuses to choose between two measurements of one arm.
    """
    for path, payload in files:
        if "arms" not in payload:
            raise ValueError(f"Latency file {path} lacks the entries ['arms']")
    holders = [(path, payload) for path, payload in files if arm in payload["arms"]]
    if not holders:
        raise ValueError(
            f"The live condition of {arm} needs its measured latency, but none "
            f"of the supplied latency files measures it: "
            f"{[str(path) for path, _ in files]} (--latency-json)"
        )
    if len(holders) > 1:
        raise ValueError(
            f"Arm {arm} is measured in more than one supplied latency file: "
            f"{[str(path) for path, _ in holders]}; supply exactly one "
            "measurement per live arm"
        )
    return holders[0]


def checked_latency_measurement(
    payload: dict[str, Any],
    source: Path,
    arm: str,
    control_period_s: float,
    teacher_sha256: str,
    student_sha256: str | None,
    sampler_kind: str,
    num_steps: int,
    nfe: int,
    hardware: dict[str, Any],
    snapshots_sha256: str,
) -> dict[str, Any]:
    """Validate one arm's stored measurement before a live study uses its ``L``.

    ``payload`` is the content of the latency file ``source``; the remaining
    arguments describe the study about to run: its control period (seconds),
    the checkpoints and sampler behind the arm's policy (``student_sha256`` is
    ``None`` for a teacher arm), its :func:`hardware_record` and its snapshot
    file. A ``ValueError`` listing every problem is raised unless

    * the measurement used the study's control period and
      ``ceil(median / control period)`` reproduces the stored ``L`` (final
      Sec. 5: ``L = ceil(tau / Delta t)``);
    * it timed this teacher checkpoint (and, for the student arm, this student
      checkpoint) with this sampler kind, step count and evaluation count;
    * it was taken at batch size 1 in fp32 on the device used for the study
      (final Alg. 8), compared by :func:`same_device`.

    The snapshot file whose histories were timed is recorded and compared but a
    difference is not an error: ``L`` is a fixed integer per policy (final
    Sec. 5) and the snapshot set may be enlarged without re-measuring (final
    Sec. 7). Returns the measurement with its provenance, for the study record.
    """
    missing = [key for key in REQUIRED_FILE_KEYS if key not in payload]
    if missing:
        raise ValueError(f"Latency file {source} lacks the entries {missing}")
    if arm not in payload["arms"]:
        raise ValueError(
            f"Latency file {source} holds no measurement of arm {arm}; "
            f"measured arms: {sorted(payload['arms'])}"
        )
    measured = payload["arms"][arm]
    missing = [key for key in REQUIRED_ARM_KEYS if key not in measured]
    if missing:
        raise ValueError(
            f"The measurement of {arm} in {source} lacks the entries {missing}"
        )
    problems: list[str] = []
    median_s = measured["median_s"]
    period_s = measured["control_period_s"]
    if not math.isclose(period_s, control_period_s, rel_tol=1e-9):
        problems.append(
            f"control_period_s: measured with {period_s} s, study uses "
            f"{control_period_s} s"
        )
    if not (math.isfinite(median_s) and median_s > 0):
        problems.append(f"median_s: {median_s} is not a positive finite latency")
    else:
        expected_steps = latency_steps(median_s, control_period_s)
        if measured["latency_steps"] != expected_steps:
            problems.append(
                f"latency_steps: stored L = {measured['latency_steps']}, but "
                f"ceil({median_s} s / {control_period_s} s) = {expected_steps}"
            )
    measured_teacher = payload["teacher_checkpoint"]["sha256"]
    if measured_teacher != teacher_sha256:
        problems.append(
            f"teacher_checkpoint.sha256: measured {measured_teacher}, study "
            f"runs {teacher_sha256}"
        )
    student_record = payload["student_checkpoint"]
    measured_student = None if student_record is None else student_record["sha256"]
    if student_sha256 is not None and measured_student != student_sha256:
        problems.append(
            f"student_checkpoint.sha256: measured {measured_student}, study "
            f"runs {student_sha256}"
        )
    for key, expected in (
        ("sampler_kind", sampler_kind),
        ("num_steps", num_steps),
        ("nfe", nfe),
    ):
        if measured[key] != expected:
            problems.append(f"{key}: measured {measured[key]}, study runs {expected}")
    for key, expected in (
        ("batch_size", MEASUREMENT_BATCH_SIZE),
        ("dtype", MEASUREMENT_DTYPE),
    ):
        if payload[key] != expected:
            problems.append(f"{key}: measured {payload[key]}, required {expected}")
    if not same_device(payload["hardware"], hardware):
        problems.append(
            f"hardware: measured on {payload['hardware']}, study runs on {hardware}"
        )
    if problems:
        raise ValueError(
            f"The latency measurement of {arm} in {source} cannot be used for "
            f"this study: {problems}"
        )
    measured_snapshots = payload["snapshots"]["sha256"]
    record = {key: value for key, value in measured.items() if key != "samples_s"}
    record.update(
        {
            "source": str(source),
            "source_sha256": sha256_of_file(source),
            "measured_at": payload.get("timestamp"),
            "measured_git_hash": payload.get("git_hash"),
            "hardware": payload["hardware"],
            "teacher_checkpoint_sha256": measured_teacher,
            "student_checkpoint_sha256": measured_student,
            "snapshots_sha256": measured_snapshots,
            "same_snapshots_as_study": measured_snapshots == snapshots_sha256,
            "batch_size": payload["batch_size"],
            "dtype": payload["dtype"],
        }
    )
    return record


def run_latency(
    study_cfg: Config,
    teacher_checkpoint: Path,
    student_checkpoint: Path | None,
    snapshot_dir: Path,
    arms: Sequence[str],
    output_dir: Path,
    device: str,
) -> dict[str, Any]:
    """Measure every arm in ``arms`` on the stored snapshot histories; write JSON."""
    # Imported here: the recovery study imports this module to validate the
    # measurements it consumes, so the dependency at import time runs that way.
    from diff_dist.recovery import load_policies, load_snapshots

    snapshots, snapshot_meta = load_snapshots(snapshot_dir)
    histories = [snapshot.history for snapshot in snapshots]
    bundle = load_policies(teacher_checkpoint, student_checkpoint, arms, device)
    snapshot_teacher = snapshot_meta["teacher_checkpoint"]["sha256"]
    if snapshot_teacher != bundle.teacher_sha256:
        raise ValueError(
            f"Snapshots were collected with teacher {snapshot_teacher}, not with "
            f"the supplied checkpoint {bundle.teacher_sha256}"
        )
    latency_cfg = study_cfg.latency
    check_control_period(latency_cfg.control_period_s)
    synchronize = device_synchronizer(device)
    measurements: dict[str, Any] = {}
    for arm in arms:
        policy = bundle.policies[arm]
        rng = torch.Generator(device=device).manual_seed(latency_cfg.noise_seed)
        result = measure_latency(
            policy.plan,
            histories,
            rng,
            latency_cfg.n_warmup,
            latency_cfg.n_measure,
            latency_cfg.control_period_s,
            synchronize,
        )
        result["sampler_kind"] = policy.sampler_kind
        result["num_steps"] = policy.num_steps
        result["nfe"] = policy.nfe
        measurements[arm] = result
        logger.info(
            "%s: median %.2f ms, p95 %.2f ms, mean %.2f ms, NFE %d, L = %d",
            arm,
            1e3 * result["median_s"],
            1e3 * result["p95_s"],
            1e3 * result["mean_s"],
            policy.nfe,
            result["latency_steps"],
        )
    payload = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_hash": git_hash(),
        "config": to_dict(study_cfg),
        "teacher_checkpoint": {
            "path": str(teacher_checkpoint),
            "sha256": bundle.teacher_sha256,
        },
        "student_checkpoint": bundle.student_record,
        "snapshots": {
            "path": str(snapshot_dir),
            "sha256": snapshot_meta["arrays_sha256"],
        },
        "hardware": hardware_record(device),
        "manifest": build_manifest(bundle.teacher_cfg.data.zarr_path, device),
        "batch_size": MEASUREMENT_BATCH_SIZE,
        "dtype": MEASUREMENT_DTYPE,
        "arms": measurements,
    }
    if ARM_TEACHER_REFERENCE in measurements and ARM_STUDENT in measurements:
        # Speed-up: teacher median over student median (milestone report Sec. 3.3).
        payload["speedup_teacher_over_student"] = (
            measurements[ARM_TEACHER_REFERENCE]["median_s"]
            / measurements[ARM_STUDENT]["median_s"]
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / LATENCY_JSON_NAME
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)
    logger.info("Wrote %s", path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--override", action="append", default=[], help="section.key=value (repeatable)"
    )
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--student-checkpoint", type=Path, default=None)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument(
        "--arms", nargs="+", required=True, choices=sorted(ARM_SAMPLERS)
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    setup_logging(args.output_dir / "latency.log")
    study_cfg = apply_overrides(load_config(args.config), args.override)
    run_latency(
        study_cfg,
        args.teacher_checkpoint,
        args.student_checkpoint,
        args.snapshots,
        args.arms,
        args.output_dir,
        resolve_device(args.device),
    )


if __name__ == "__main__":
    main()
