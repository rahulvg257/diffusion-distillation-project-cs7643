#!/usr/bin/env bash
# Unattended student run on the lab TITAN RTX: final spec Sec. 10, steps 2, 3 and 5.
#
#   1. preflight   git state, CUDA, teacher checkpoint, free disk, test suite
#   2. gate        warm-start gate on the real teacher checkpoint (aborts on failure)
#   3. probe       two student epochs at published widths: step time, peak memory,
#                  both gradient norms, checkpoint size
#   4. plan        E_S fixed from the measured time (scripts/titan/plan_student_run.py):
#                  TARGET_EPOCHS if it fits BUDGET_HOURS, else the largest multiple of
#                  the validation interval that does; below MIN_EPOCHS the run stops
#   5. train       the full student run, with the exploratory epoch-0 validation;
#                  resumed from latest.pt up to MAX_RESUMES times if it dies
#
# E_S is not changed once step 5 has started: the cosine schedule depends on it.
#
# Run from the repository root, detached from the terminal:
#   mkdir -p outputs
#   nohup bash scripts/titan/overnight_student.sh > outputs/overnight_student.out 2>&1 &
# and follow it with
#   tail -f outputs/overnight_student.out
#
# Every setting below can be overridden from the environment, for example
#   BUDGET_HOURS=14 nohup bash scripts/titan/overnight_student.sh > ... &
set -euo pipefail

CONFIG="${CONFIG:-configs/student_pusht.yaml}"
RUN_DIR="${RUN_DIR:-outputs/student_pusht_seed42}"
PROBE_DIR="${PROBE_DIR:-outputs/student_timing_probe}"
GATE_DIR="${GATE_DIR:-outputs/student_warm_start_gate}"
TARGET_EPOCHS="${TARGET_EPOCHS:-100}"     # E_S proposed in the spec
VALIDATE_EVERY="${VALIDATE_EVERY:-10}"    # k_val
MIN_EPOCHS="${MIN_EPOCHS:-50}"            # below this the run stops instead of shrinking
BUDGET_HOURS="${BUDGET_HOURS:-30}"        # wall-time budget of the main run
MIN_FREE_GB="${MIN_FREE_GB:-80}"          # checked before anything else runs
MAX_RESUMES="${MAX_RESUMES:-1}"
RUN_TESTS="${RUN_TESTS:-1}"
REQUIRE_CUDA="${REQUIRE_CUDA:-1}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-}"    # space-separated section.key=value
UV_RUN="${UV_RUN:-uv run}"

# The spec fixes the probe at two epochs with one validation and one checkpoint.
PROBE_EPOCHS=2

# pygame renders off-screen only; the dummy driver keeps it from looking for a display.
export SDL_VIDEODRIVER=dummy

STAGE="start"
banner() {
    STAGE="$1"
    echo
    echo "===== [$(date '+%Y-%m-%d %H:%M:%S')] ${STAGE} ====="
}
on_exit() {
    local status=$?
    echo
    if [ "${status}" -eq 0 ]; then
        echo "===== [$(date '+%Y-%m-%d %H:%M:%S')] FINISHED OK ====="
    else
        echo "===== [$(date '+%Y-%m-%d %H:%M:%S')] FAILED in stage '${STAGE}' (exit ${status}) ====="
    fi
}
trap on_exit EXIT

extra_override_args=()
for item in ${EXTRA_OVERRIDES}; do
    extra_override_args+=(--override "${item}")
done

# ----- 1. preflight ---------------------------------------------------------------
banner "preflight"
echo "host: $(hostname)"
echo "commit: $(git rev-parse HEAD)"
echo "tracked files that differ from the commit:"
git status --short --untracked-files=no
for path in "${RUN_DIR}" "${PROBE_DIR}" "${GATE_DIR}"; do
    if [ -e "${path}" ]; then
        echo "ERROR: ${path} already exists; move it away or choose another directory" >&2
        exit 1
    fi
done
if [ ! -f "${CONFIG}" ]; then
    echo "ERROR: config ${CONFIG} not found" >&2
    exit 1
fi
${UV_RUN} python - "${CONFIG}" "${REQUIRE_CUDA}" <<'PY'
import sys
from pathlib import Path

import torch

from diff_dist.config import load_config

cfg = load_config(Path(sys.argv[1]))
require_cuda = sys.argv[2] == "1"
print("torch", torch.__version__, "cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("cudnn.allow_tf32:", torch.backends.cudnn.allow_tf32)
    print("cuda.matmul.allow_tf32:", torch.backends.cuda.matmul.allow_tf32)
elif require_cuda:
    sys.exit("ERROR: CUDA is not available")
teacher = Path(cfg.student.teacher_checkpoint)
if not teacher.is_file():
    sys.exit(f"ERROR: teacher checkpoint {teacher} not found")
if not Path(cfg.data.zarr_path).is_dir():
    sys.exit(f"ERROR: dataset {cfg.data.zarr_path} not found")
print("teacher checkpoint:", teacher, f"({teacher.stat().st_size / 1024**3:.2f} GiB)")
PY
if command -v nvidia-smi > /dev/null; then
    nvidia-smi
fi
mkdir -p outputs
free_gb=$(df -Pk outputs | awk 'NR == 2 {printf "%d", $4 / 1024 / 1024}')
echo "free disk under outputs/: ${free_gb} GB (need ${MIN_FREE_GB} GB)"
if [ "${free_gb}" -lt "${MIN_FREE_GB}" ]; then
    echo "ERROR: not enough free disk space" >&2
    exit 1
fi
if [ "${RUN_TESTS}" = "1" ]; then
    banner "test suite"
    DIFF_DIST_TEST_REAL_TEACHER=1 ${UV_RUN} pytest -q
fi

# ----- 2. warm-start gate ---------------------------------------------------------
banner "warm-start gate"
${UV_RUN} python -m diff_dist.warm_start_gate \
    --config "${CONFIG}" \
    --output-dir "${GATE_DIR}" \
    ${extra_override_args[@]+"${extra_override_args[@]}"}

# ----- 3. timing probe ------------------------------------------------------------
banner "timing probe (${PROBE_EPOCHS} epochs)"
probe_start=$(date +%s)
${UV_RUN} python -m diff_dist.distill \
    --config "${CONFIG}" \
    --override "train.epochs=${PROBE_EPOCHS}" \
    --override "train.validate_every_epochs=${PROBE_EPOCHS}" \
    --override "train.checkpoint_every_epochs=${PROBE_EPOCHS}" \
    --override "train.output_dir=${PROBE_DIR}" \
    ${extra_override_args[@]+"${extra_override_args[@]}"}
probe_wall=$(( $(date +%s) - probe_start ))
echo "probe wall time: ${probe_wall} s"
checkpoint_bytes=$(wc -c < "${PROBE_DIR}/checkpoints/latest.pt" | tr -d ' ')
echo "one checkpoint: ${checkpoint_bytes} bytes"
# A two-epoch student has no further use; its three checkpoint copies would
# otherwise count against the disk space of the main run.
rm -rf "${PROBE_DIR}/checkpoints"

# ----- 4. fix E_S -----------------------------------------------------------------
banner "fix E_S from the probe"
epochs=$(${UV_RUN} python scripts/titan/plan_student_run.py \
    --probe-dir "${PROBE_DIR}" \
    --probe-wall-seconds "${probe_wall}" \
    --checkpoint-bytes "${checkpoint_bytes}" \
    --target-epochs "${TARGET_EPOCHS}" \
    --validate-every "${VALIDATE_EVERY}" \
    --min-epochs "${MIN_EPOCHS}" \
    --budget-hours "${BUDGET_HOURS}" \
    --disk-path outputs \
    --output "${PROBE_DIR}/plan.json" | tail -n 1)
echo "E_S = ${epochs}"

# ----- 5. main run ----------------------------------------------------------------
banner "main run (E_S = ${epochs})"
main_args=(
    --config "${CONFIG}"
    --override "train.epochs=${epochs}"
    --override "train.validate_every_epochs=${VALIDATE_EVERY}"
    --override "train.checkpoint_every_epochs=${VALIDATE_EVERY}"
    --override "train.output_dir=${RUN_DIR}"
    ${extra_override_args[@]+"${extra_override_args[@]}"}
)
latest="${RUN_DIR}/checkpoints/latest.pt"
finished=0
if ${UV_RUN} python -m diff_dist.distill "${main_args[@]}" --validate-warm-start; then
    finished=1
fi
resumes=0
while [ "${finished}" -eq 0 ] && [ "${resumes}" -lt "${MAX_RESUMES}" ] && [ -f "${latest}" ]; do
    resumes=$(( resumes + 1 ))
    banner "main run died; resume ${resumes} of ${MAX_RESUMES} from ${latest}"
    if command -v nvidia-smi > /dev/null; then
        nvidia-smi
    fi
    if ${UV_RUN} python -m diff_dist.distill "${main_args[@]}" --resume "${latest}"; then
        finished=1
    fi
done
if [ "${finished}" -eq 0 ]; then
    echo "ERROR: the main run did not finish; see ${RUN_DIR}/distill.log" >&2
    exit 1
fi

banner "summary"
echo "plan: ${PROBE_DIR}/plan.json"
echo "selection:"
cat "${RUN_DIR}/selection.json"
echo
ls -lh "${RUN_DIR}/checkpoints"
