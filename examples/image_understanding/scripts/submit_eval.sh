#!/bin/bash
# Usage: submit_eval.sh <step> <config> <checkpoint> <tasks> <output> [overrides...]
# The --eval-command of train_stage.sh: every EVAL_EVERY steps, submits EVAL_JOB_SCRIPT
# on a hard-linked snapshot of the checkpoint under EVAL_SNAPSHOT_DIR.

set -euo pipefail

STEP="${1:?Usage: submit_eval.sh <step> <config> <checkpoint> <tasks> <output> [overrides...]}"
CONFIG="${2:?Usage: submit_eval.sh <step> <config> <checkpoint> <tasks> <output> [overrides...]}"
CHECKPOINT="${3:?Usage: submit_eval.sh <step> <config> <checkpoint> <tasks> <output> [overrides...]}"
TASKS="${4:?Usage: submit_eval.sh <step> <config> <checkpoint> <tasks> <output> [overrides...]}"
OUTPUT="${5:?Usage: submit_eval.sh <step> <config> <checkpoint> <tasks> <output> [overrides...]}"
shift 5

EVAL_EVERY="${EVAL_EVERY:-5000}"
if [ $((STEP % EVAL_EVERY)) -ne 0 ]; then
    echo "Step ${STEP} is not a multiple of EVAL_EVERY=${EVAL_EVERY}: not evaluated"
    exit 0
fi

SNAPSHOT_DIR="${EVAL_SNAPSHOT_DIR:-$(dirname "${CHECKPOINT}")-eval-snapshots}"
SNAPSHOT="${SNAPSHOT_DIR}/$(basename "${CHECKPOINT}")"
mkdir -p "${SNAPSHOT_DIR}"
if [ ! "${SNAPSHOT}/metadata.json" -ef "${CHECKPOINT}/metadata.json" ]; then
    rm -rf "${SNAPSHOT}" "${SNAPSHOT}.partial"
    cp -al "${CHECKPOINT}" "${SNAPSHOT}.partial"
    mv "${SNAPSHOT}.partial" "${SNAPSHOT}"
fi

sbatch --parsable --job-name="eval-$(basename "${CHECKPOINT}")" \
    "${EVAL_JOB_SCRIPT:-examples/image_understanding/configs/evaluate_checkpoint.sbatch}" \
    "${CONFIG}" "${SNAPSHOT}" "${TASKS}" "${OUTPUT}" "$@"
