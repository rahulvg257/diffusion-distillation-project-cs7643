"""Turn a student timing probe into the epoch count of the main run.

Final spec Sec. 10, step 3: two student epochs are timed at published widths, and
``E_S`` is fixed from the measured time before the main run. This script applies a
rule that depends on time and disk space only, never on a validation score:

    E_S = the largest multiple of the validation interval that is <= the target
          epoch count and whose projected wall time fits the budget.

The projection is ``E_S * steps_per_epoch * seconds_per_step`` plus one overhead per
validation, where the overhead is everything in the probe's wall time that was not a
training step (start-up, one validation, one checkpoint). Start-up is therefore
charged once per validation, which over-estimates the main run slightly.

The chosen epoch count is the only line written to stdout; the full record goes to
``--output`` as JSON. Exit status: 0 on success, 2 if no admissible epoch count fits
the budget, 3 if the disk cannot hold the checkpoints of the main run.
"""

import argparse
import json
import logging
import shutil
import statistics
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger("plan_student_run")

STEP_METRICS_FILE = "step_metrics.jsonl"
EPOCH_METRICS_FILE = "metrics.jsonl"
SECONDS_PER_HOUR = 3600.0
BYTES_PER_GIB = 1024**3
# Besides one file per validated epoch the trainer keeps best.pt and latest.pt.
EXTRA_CHECKPOINT_FILES = 2
# Head-room on the disk estimate for logs, validation records and file-system slack.
DISK_SAFETY_FACTOR = 1.05
EXIT_NO_EPOCH_COUNT_FITS = 2
EXIT_DISK_TOO_SMALL = 3


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one JSON record per non-empty line."""
    if not path.is_file():
        raise FileNotFoundError(f"The probe did not write {path}")
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def summarize_probe(probe_dir: Path) -> dict[str, Any]:
    """Step time, steps per epoch, peak memory and gradient norms of a probe run.

    ``seconds_per_step`` in the step log is the running mean since the start of the
    epoch, so the last record of each epoch is that epoch's mean; the summary takes
    the mean of those over the probe's epochs.
    """
    step_records = read_jsonl(probe_dir / STEP_METRICS_FILE)
    epoch_records = [
        record
        for record in read_jsonl(probe_dir / EPOCH_METRICS_FILE)
        if not record.get("exploratory", False)
    ]
    if not step_records:
        raise ValueError(
            f"{probe_dir / STEP_METRICS_FILE} is empty; train.log_every_steps must "
            "not exceed the number of steps per epoch"
        )
    if not epoch_records:
        raise ValueError(f"{probe_dir / EPOCH_METRICS_FILE} holds no training epoch")

    last_record_of_epoch: dict[int, dict[str, Any]] = {}
    for record in step_records:
        last_record_of_epoch[record["epoch"]] = record
    seconds_per_step = statistics.fmean(
        record["seconds_per_step"] for record in last_record_of_epoch.values()
    )

    first_epoch = min(epoch_records, key=lambda record: record["epoch"])
    steps_per_epoch = first_epoch["global_step"] // first_epoch["epoch"]
    peak_memory = [
        record["peak_memory_bytes"]
        for record in epoch_records
        if "peak_memory_bytes" in record
    ]
    return {
        "n_epochs": len(epoch_records),
        "n_step_records": len(step_records),
        "steps_per_epoch": steps_per_epoch,
        "seconds_per_step": seconds_per_step,
        "seconds_per_step_by_epoch": {
            str(epoch): record["seconds_per_step"]
            for epoch, record in sorted(last_record_of_epoch.items())
        },
        "peak_memory_gib": (max(peak_memory) / BYTES_PER_GIB if peak_memory else None),
        "median_ctm_last_layer_grad_norm": statistics.median(
            record["ctm_last_layer_grad_norm"] for record in step_records
        ),
        "median_dsm_last_layer_grad_norm": statistics.median(
            record["dsm_last_layer_grad_norm"] for record in step_records
        ),
        "median_dsm_weight": statistics.median(
            record["dsm_weight"] for record in step_records
        ),
    }


def projected_hours(
    epochs: int,
    validate_every: int,
    steps_per_epoch: int,
    seconds_per_step: float,
    overhead_seconds_per_validation: float,
) -> float:
    """Projected wall time in hours of a run of ``epochs`` epochs."""
    training_seconds = epochs * steps_per_epoch * seconds_per_step
    validation_seconds = (epochs // validate_every) * overhead_seconds_per_validation
    return (training_seconds + validation_seconds) / SECONDS_PER_HOUR


def choose_epochs(
    target_epochs: int,
    validate_every: int,
    min_epochs: int,
    budget_hours: float,
    steps_per_epoch: int,
    seconds_per_step: float,
    overhead_seconds_per_validation: float,
) -> tuple[int | None, dict[str, float]]:
    """Largest admissible epoch count within the budget, and every projection.

    Admissible counts are the multiples of ``validate_every`` between ``min_epochs``
    and ``target_epochs``, because the trainer requires the last epoch to be a
    validation epoch. Returns ``None`` for the count if none fits.
    """
    if target_epochs % validate_every != 0:
        raise ValueError(
            f"target epochs {target_epochs} is not a multiple of the validation "
            f"interval {validate_every}"
        )
    projections: dict[str, float] = {}
    chosen: int | None = None
    for epochs in range(target_epochs, 0, -validate_every):
        if epochs < min_epochs:
            break
        hours = projected_hours(
            epochs,
            validate_every,
            steps_per_epoch,
            seconds_per_step,
            overhead_seconds_per_validation,
        )
        projections[str(epochs)] = hours
        if chosen is None and hours <= budget_hours:
            chosen = epochs
    return chosen, projections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument(
        "--probe-wall-seconds",
        type=float,
        required=True,
        help="Wall time of the whole probe command",
    )
    parser.add_argument(
        "--checkpoint-bytes",
        type=int,
        required=True,
        help="Size of one checkpoint written by the probe",
    )
    parser.add_argument("--target-epochs", type=int, required=True)
    parser.add_argument("--validate-every", type=int, required=True)
    parser.add_argument("--min-epochs", type=int, required=True)
    parser.add_argument("--budget-hours", type=float, required=True)
    parser.add_argument(
        "--disk-path",
        type=Path,
        required=True,
        help="Existing directory on the file system that will hold the main run",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr, format="%(name)s: %(message)s"
    )

    probe = summarize_probe(args.probe_dir)
    training_seconds = (
        probe["n_epochs"] * probe["steps_per_epoch"] * probe["seconds_per_step"]
    )
    overhead_seconds = args.probe_wall_seconds - training_seconds
    if overhead_seconds < 0:
        raise ValueError(
            f"Probe wall time {args.probe_wall_seconds:.1f} s is shorter than its "
            f"training time {training_seconds:.1f} s; the inputs are inconsistent"
        )
    chosen, projections = choose_epochs(
        args.target_epochs,
        args.validate_every,
        args.min_epochs,
        args.budget_hours,
        probe["steps_per_epoch"],
        probe["seconds_per_step"],
        overhead_seconds,
    )

    record: dict[str, Any] = {
        "probe_dir": str(args.probe_dir),
        "probe": probe,
        "probe_wall_seconds": args.probe_wall_seconds,
        "overhead_seconds_per_validation": overhead_seconds,
        "checkpoint_gib": args.checkpoint_bytes / BYTES_PER_GIB,
        "target_epochs": args.target_epochs,
        "validate_every": args.validate_every,
        "min_epochs": args.min_epochs,
        "budget_hours": args.budget_hours,
        "projected_hours_by_epochs": projections,
        "chosen_epochs": chosen,
    }
    logger.info(
        "probe: %.3f s/step, %d steps/epoch, peak memory %s GiB, "
        "median |g_C[L]| %.3e, median |g_D[L]| %.3e, median w %.3e",
        probe["seconds_per_step"],
        probe["steps_per_epoch"],
        (
            f"{probe['peak_memory_gib']:.2f}"
            if probe["peak_memory_gib"] is not None
            else "not recorded"
        ),
        probe["median_ctm_last_layer_grad_norm"],
        probe["median_dsm_last_layer_grad_norm"],
        probe["median_dsm_weight"],
    )
    for epochs, hours in projections.items():
        logger.info("projection: %s epochs -> %.1f h", epochs, hours)

    exit_status = 0
    if chosen is None:
        logger.error(
            "No epoch count between %d and %d fits the budget of %.1f h",
            args.min_epochs,
            args.target_epochs,
            args.budget_hours,
        )
        exit_status = EXIT_NO_EPOCH_COUNT_FITS
    else:
        n_files = chosen // args.validate_every + EXTRA_CHECKPOINT_FILES
        needed_bytes = n_files * args.checkpoint_bytes * DISK_SAFETY_FACTOR
        free_bytes = shutil.disk_usage(args.disk_path).free
        record["disk"] = {
            "checkpoint_files": n_files,
            "needed_gib": needed_bytes / BYTES_PER_GIB,
            "free_gib": free_bytes / BYTES_PER_GIB,
        }
        logger.info(
            "chosen E_S = %d (%.1f h projected); %d checkpoint files need %.1f GiB, "
            "%.1f GiB free",
            chosen,
            projections[str(chosen)],
            n_files,
            needed_bytes / BYTES_PER_GIB,
            free_bytes / BYTES_PER_GIB,
        )
        if free_bytes < needed_bytes:
            logger.error("Not enough free disk space for the main run")
            exit_status = EXIT_DISK_TOO_SMALL

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        json.dump(record, handle, indent=2)
    if exit_status != 0:
        sys.exit(exit_status)
    print(chosen)


if __name__ == "__main__":
    main()
