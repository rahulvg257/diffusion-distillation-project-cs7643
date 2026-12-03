#!/usr/bin/env bash
# Everything after student training, unattended: final spec Sec. 10, steps 4-6.
#
# Start it while scripts/titan/overnight_student.sh is still training; it waits.
#
#   1. snapshots    CollectSnapshots with the reference check against the stored
#                   test-seed evaluation. Runs at once, next to training, if the GPU
#                   has SNAPSHOT_MIN_FREE_MIB free; otherwise after training.
#   2. wait         until the training log reports FINISHED OK (stops on FAILED)
#   3. test eval    S-1 on the test seeds
#   4. latency      T-H18 and S-1, with nothing else on the GPU; nvidia-smi is
#                   recorded before and after
#   5. recovery     one cell (arm x timing) per process, in priority order:
#                   the live arms paused (H1), the live arms live (H2), the other
#                   arms paused in the config's order (H3 Heun, then Euler)
#   6. Euler arms on the test seeds, action gap
#   analysis        after the H1 cells, after the H2 cells and at the end, over every
#                   cell finished so far
#
# No new recovery cell, evaluation or action gap starts after CUTOFF; a failed cell
# is recorded in timeline.tsv and the chain continues. Finished cells are skipped, so
# the script can be started again after an interruption.
#
#   CUTOFF="2026-12-04 10:00" nohup bash scripts/titan/after_training.sh \
#       > outputs/after_training.out 2>&1 &
set -uo pipefail

if [ -z "${CUTOFF:-}" ]; then
    echo "ERROR: set CUTOFF=\"YYYY-MM-DD HH:MM\" (local time); nothing new starts after it" >&2
    exit 1
fi
CONFIG="${CONFIG:-configs/recovery_pusht.yaml}"
TEACHER="${TEACHER:-outputs/teacher_pusht_seed42/checkpoints/best.pt}"
TEACHER_TEST_DIR="${TEACHER_TEST_DIR:-outputs/teacher_pusht_seed42/test}"
REFERENCE_EVAL="${REFERENCE_EVAL:-${TEACHER_TEST_DIR}/heun_N18/eval.json}"
STUDENT_RUN="${STUDENT_RUN:-outputs/student_pusht_seed42}"
STUDENT="${STUDENT:-${STUDENT_RUN}/checkpoints/best.pt}"
TRAIN_OUT="${TRAIN_OUT:-outputs/overnight_student.out}"
STUDY_DIR="${STUDY_DIR:-outputs/recovery_seed42}"
EULER_TEST_STEPS="${EULER_TEST_STEPS:-18 8 4 2}"
SNAPSHOT_MIN_FREE_MIB="${SNAPSHOT_MIN_FREE_MIB:-6000}"
POLL_SECONDS="${POLL_SECONDS:-60}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-}"    # space-separated section.key=value
UV_RUN="${UV_RUN:-uv run}"

STUDENT_ARM="S-1"
SNAPSHOT_DIR="${STUDY_DIR}/snapshots"
LATENCY_DIR="${STUDY_DIR}/latency"
CELL_DIR="${STUDY_DIR}/cells"
TIMELINE="${STUDY_DIR}/timeline.tsv"

export SDL_VIDEODRIVER=dummy

to_epoch() {
    # GNU date first, BSD date (macOS) second.
    date -d "$1" +%s 2> /dev/null || date -j -f "%Y-%m-%d %H:%M" "$1" +%s
}
if ! cutoff_epoch=$(to_epoch "${CUTOFF}"); then
    echo "ERROR: cannot read CUTOFF='${CUTOFF}'; use \"YYYY-MM-DD HH:MM\"" >&2
    exit 1
fi
past_cutoff() { [ "$(date +%s)" -ge "${cutoff_epoch}" ]; }

banner() {
    echo
    echo "===== [$(date '+%Y-%m-%d %H:%M:%S')] $1 ====="
}
# One line per step: name, outcome, wall seconds.
record() { printf '%s\t%s\t%s\t%s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$1" "$2" "$3" >> "${TIMELINE}"; }
# run_step NAME COMMAND...: run, time and record a step; never stops the chain.
run_step() {
    local name="$1"
    shift
    banner "${name}"
    local start
    start=$(date +%s)
    if "$@"; then
        record "${name}" "ok" "$(( $(date +%s) - start ))"
        return 0
    fi
    echo "WARNING: step '${name}' failed; continuing" >&2
    record "${name}" "FAILED" "$(( $(date +%s) - start ))"
    return 1
}
gpu_state() {
    if command -v nvidia-smi > /dev/null; then
        nvidia-smi
        nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
    else
        echo "nvidia-smi not available on $(hostname)"
    fi
}

extra_override_args=()
for item in ${EXTRA_OVERRIDES}; do
    extra_override_args+=(--override "${item}")
done

mkdir -p "${STUDY_DIR}" "${CELL_DIR}"
banner "start"
echo "host: $(hostname)   commit: $(git rev-parse HEAD)   cutoff: ${CUTOFF}"
for path in "${CONFIG}" "${TEACHER}" "${TRAIN_OUT}"; do
    if [ ! -f "${path}" ]; then
        echo "ERROR: ${path} not found" >&2
        exit 1
    fi
done
# Arm lists come from the study config, which holds the priority order.
if ! arm_lists=$(${UV_RUN} python - "${CONFIG}" ${extra_override_args[@]+"${extra_override_args[@]}"} <<'PY'
import sys
from pathlib import Path

from diff_dist.config import apply_overrides, load_config

overrides = [value for flag, value in zip(sys.argv[2::2], sys.argv[3::2])]
cfg = apply_overrides(load_config(Path(sys.argv[1])), overrides)
live = list(cfg.recovery.live_arms)
print(" ".join(live))
print(" ".join(arm for arm in cfg.recovery.arms if arm not in live))
PY
); then
    echo "ERROR: cannot read the arm lists from ${CONFIG}" >&2
    exit 1
fi
live_arms=$(echo "${arm_lists}" | sed -n 1p)
other_arms=$(echo "${arm_lists}" | sed -n 2p)
echo "live arms: ${live_arms}   other arms: ${other_arms}"

# ----- 1. snapshots ---------------------------------------------------------------
collect_snapshots() {
    local reference_args=()
    if [ -f "${REFERENCE_EVAL}" ]; then
        reference_args=(--reference-eval "${REFERENCE_EVAL}")
    else
        echo "WARNING: ${REFERENCE_EVAL} not found; snapshots are collected without the reference check"
        touch "${STUDY_DIR}/REFERENCE_CHECK_NOT_RUN"
    fi
    if ${UV_RUN} python -m diff_dist.recovery snapshots \
        --config "${CONFIG}" --teacher-checkpoint "${TEACHER}" \
        --output-dir "${SNAPSHOT_DIR}" \
        ${reference_args[@]+"${reference_args[@]}"} \
        ${extra_override_args[@]+"${extra_override_args[@]}"}; then
        return 0
    fi
    if [ "${#reference_args[@]}" -eq 0 ]; then
        return 1
    fi
    # The reference check is a reproducibility check of the stored evaluation; the
    # study itself only needs every arm to start from the same snapshots. Collect
    # them without the check and leave a marker so that the report states it.
    echo "WARNING: snapshot collection with the reference check failed; collecting without it"
    touch "${STUDY_DIR}/REFERENCE_CHECK_FAILED"
    ${UV_RUN} python -m diff_dist.recovery snapshots \
        --config "${CONFIG}" --teacher-checkpoint "${TEACHER}" \
        --output-dir "${SNAPSHOT_DIR}" \
        ${extra_override_args[@]+"${extra_override_args[@]}"}
}
have_snapshots() { [ -f "${SNAPSHOT_DIR}/snapshots.npz" ]; }
gpu_free_mib() {
    nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits \
        | awk -F', *' 'NR == 1 {print $1 - $2}'
}
if ! have_snapshots; then
    # The timing probe must have the GPU to itself: nothing starts before the
    # training script has reached its main run.
    banner "waiting for the main run to start (${TRAIN_OUT})"
    until grep -q "main run (E_S\|FINISHED OK =====\|FAILED in stage" "${TRAIN_OUT}"; do
        sleep "${POLL_SECONDS}"
    done
    if ! command -v nvidia-smi > /dev/null; then
        run_step "snapshots" collect_snapshots
    elif [ "$(gpu_free_mib)" -ge "${SNAPSHOT_MIN_FREE_MIB}" ]; then
        run_step "snapshots (next to training)" collect_snapshots
    else
        echo "GPU has less than ${SNAPSHOT_MIN_FREE_MIB} MiB free; snapshots wait for training"
    fi
fi

# ----- 2. wait for training -------------------------------------------------------
banner "waiting for ${TRAIN_OUT}"
until grep -q "FINISHED OK =====\|FAILED in stage" "${TRAIN_OUT}"; do
    sleep "${POLL_SECONDS}"
done
if grep -q "FAILED in stage" "${TRAIN_OUT}"; then
    echo "ERROR: training failed; see ${TRAIN_OUT}" >&2
    record "training" "FAILED" "0"
    exit 1
fi
if [ ! -f "${STUDENT}" ]; then
    echo "ERROR: student checkpoint ${STUDENT} not found" >&2
    exit 1
fi
echo "training finished; student checkpoint ${STUDENT}"
if ! have_snapshots; then
    run_step "snapshots" collect_snapshots
fi
if ! have_snapshots; then
    echo "ERROR: no snapshots; the recovery study cannot run" >&2
    exit 1
fi

# ----- 3. S-1 on the test seeds ---------------------------------------------------
student_test_dir="${STUDENT_RUN}/test/student"
if [ ! -f "${student_test_dir}/eval.json" ]; then
    run_step "test evaluation ${STUDENT_ARM}" ${UV_RUN} python -m diff_dist.evaluate \
        --checkpoint "${TEACHER}" --student-checkpoint "${STUDENT}" \
        --seed-set test --sampler-kind student --output-dir "${student_test_dir}"
fi

# ----- 4. latency -----------------------------------------------------------------
measure_latency() {
    mkdir -p "${LATENCY_DIR}"
    gpu_state > "${LATENCY_DIR}/gpu_before.txt" 2>&1
    cat "${LATENCY_DIR}/gpu_before.txt"
    # shellcheck disable=SC2086
    ${UV_RUN} python -m diff_dist.latency \
        --config "${CONFIG}" --teacher-checkpoint "${TEACHER}" \
        --student-checkpoint "${STUDENT}" --snapshots "${SNAPSHOT_DIR}" \
        --arms ${live_arms} --output-dir "${LATENCY_DIR}" \
        ${extra_override_args[@]+"${extra_override_args[@]}"}
    local status=$?
    gpu_state > "${LATENCY_DIR}/gpu_after.txt" 2>&1
    return "${status}"
}
if [ ! -f "${LATENCY_DIR}/latency.json" ]; then
    run_step "latency ${live_arms}" measure_latency
fi

# ----- 5. recovery cells and analysis ---------------------------------------------
run_cell() {
    local arm="$1" timing="$2"
    local out="${CELL_DIR}/${arm}_${timing}"
    if [ -f "${out}/recovery.json" ]; then
        echo "cell ${arm} ${timing}: already finished"
        return 0
    fi
    if past_cutoff; then
        echo "cell ${arm} ${timing}: skipped, past the cutoff ${CUTOFF}"
        record "recovery ${arm} ${timing}" "skipped (cutoff)" "0"
        return 0
    fi
    local latency_args=()
    if [ "${timing}" = "live" ]; then
        latency_args=(--latency-json "${LATENCY_DIR}/latency.json")
    fi
    run_step "recovery ${arm} ${timing}" ${UV_RUN} python -m diff_dist.recovery study \
        --config "${CONFIG}" --teacher-checkpoint "${TEACHER}" \
        --student-checkpoint "${STUDENT}" --snapshots "${SNAPSHOT_DIR}" \
        --arms "${arm}" --timings "${timing}" --output-dir "${out}" \
        ${latency_args[@]+"${latency_args[@]}"} \
        ${extra_override_args[@]+"${extra_override_args[@]}"}
}
analysis_command() {
    # $1: output directory; $2: "with-test-evals" or "without-test-evals"
    local recovery_files=("${CELL_DIR}"/*/recovery.json)
    local args=(--recovery "${recovery_files[@]}" --output-dir "$1")
    if [ -f "${LATENCY_DIR}/latency.json" ]; then
        args+=(--latency "${LATENCY_DIR}/latency.json")
    fi
    if [ -f "${STUDY_DIR}/action_gap/action_gap.json" ]; then
        args+=(--action-gap "${STUDY_DIR}/action_gap/action_gap.json")
    fi
    if [ "$2" = "with-test-evals" ]; then
        if [ -f "${student_test_dir}/eval.json" ]; then
            args+=(--test-eval "${STUDENT_ARM}=${student_test_dir}/eval.json")
        fi
        local steps
        for steps in 18 8 4 2 1; do
            local arm="T-H${steps}"
            if [ "${steps}" = "1" ]; then arm="T-1"; fi
            if [ -f "${TEACHER_TEST_DIR}/heun_N${steps}/eval.json" ]; then
                args+=(--test-eval "${arm}=${TEACHER_TEST_DIR}/heun_N${steps}/eval.json")
            fi
        done
        for steps in ${EULER_TEST_STEPS}; do
            if [ -f "${TEACHER_TEST_DIR}/euler_N${steps}/eval.json" ]; then
                args+=(--test-eval "T-E${steps}=${TEACHER_TEST_DIR}/euler_N${steps}/eval.json")
            fi
        done
    fi
    ${UV_RUN} python -m diff_dist.analysis "${args[@]}"
}
run_analysis() {
    # $1: label of the analysis directory
    if ! ls "${CELL_DIR}"/*/recovery.json > /dev/null 2>&1; then
        echo "analysis ${1}: no finished cell yet"
        return 0
    fi
    local out="${STUDY_DIR}/analysis_${1}"
    # Stored test evaluations written before the final stage may lack fields the
    # analysis reads; the recovery analysis must not be lost to that.
    run_step "analysis ${1}" analysis_command "${out}" with-test-evals \
        || run_step "analysis ${1} without test evaluations" \
            analysis_command "${out}_no_test_evals" without-test-evals
}

for arm in ${live_arms}; do run_cell "${arm}" paused; done
run_analysis "1_h1"
if [ -f "${LATENCY_DIR}/latency.json" ]; then
    for arm in ${live_arms}; do run_cell "${arm}" live; done
else
    echo "WARNING: no latency measurement; the live cells are skipped"
    record "live cells" "skipped (no latency)" "0"
fi
run_analysis "2_h1_h2"
for arm in ${other_arms}; do run_cell "${arm}" paused; done

# ----- 6. Euler arms on the test seeds, action gap --------------------------------
for steps in ${EULER_TEST_STEPS}; do
    out="${TEACHER_TEST_DIR}/euler_N${steps}"
    if [ -f "${out}/eval.json" ] || past_cutoff; then
        continue
    fi
    run_step "test evaluation T-E${steps}" ${UV_RUN} python -m diff_dist.evaluate \
        --checkpoint "${TEACHER}" --seed-set test --sampler-kind euler \
        --num-steps "${steps}" --output-dir "${out}"
done
if [ ! -f "${STUDY_DIR}/action_gap/action_gap.json" ] && ! past_cutoff; then
    run_step "action gap" ${UV_RUN} python -m diff_dist.recovery action-gap \
        --config "${CONFIG}" --teacher-checkpoint "${TEACHER}" \
        --student-checkpoint "${STUDENT}" --snapshots "${SNAPSHOT_DIR}" \
        --output-dir "${STUDY_DIR}/action_gap" \
        ${extra_override_args[@]+"${extra_override_args[@]}"}
fi
run_analysis "3_final"

banner "timeline"
cat "${TIMELINE}"
for marker in REFERENCE_CHECK_FAILED REFERENCE_CHECK_NOT_RUN; do
    if [ -f "${STUDY_DIR}/${marker}" ]; then
        echo "NOTE: ${marker} - the snapshot reference check did not pass; state it in the report"
    fi
done
banner "DONE"
