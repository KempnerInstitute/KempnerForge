#!/bin/bash
#SBATCH --job-name=image-understanding
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=1400G
#SBATCH --exclusive
#SBATCH --time=3-00:00:00
#SBATCH --output=%x-%j.out
#SBATCH --open-mode=append
#SBATCH --signal=SIGTERM@300
# Usage: sbatch train_stage.sh <stage1|stage2> <checkpoint dir> <load path> [overrides...]
# Submit from the repository root. CONFIG and MIXTURE replace the stage's preset and
# mixture; EVAL_TASKS and EVAL_OUTPUT turn on evaluation every EVAL_EVERY steps.

set -euo pipefail

STAGE="${1:?Usage: train_stage.sh <stage1|stage2> <checkpoint dir> <load path> [overrides...]}"
CHECKPOINT_DIR="${2:?Usage: train_stage.sh <stage1|stage2> <checkpoint dir> <load path> [overrides...]}"
LOAD_PATH="${3:?Usage: train_stage.sh <stage1|stage2> <checkpoint dir> <load path> [overrides...]}"
shift 3
OVERRIDES=("$@")

EXAMPLE=examples/image_understanding
case "${STAGE}" in
    stage1)
        DEFAULT_CONFIG="${EXAMPLE}/configs/qwen3_0.6b_siglip2_p16_512_stage1.toml"
        DEFAULT_MIXTURE="${EXAMPLE}/mixtures/stage1_datacomp.toml"
        ;;
    stage2)
        DEFAULT_CONFIG="${EXAMPLE}/configs/qwen3_0.6b_siglip2_p16_512_tile3x3_stage2.toml"
        DEFAULT_MIXTURE="${EXAMPLE}/mixtures/stage2_testbed_finevision_pixmo_text.toml"
        ;;
    *)
        echo "Unknown stage '${STAGE}': expected stage1 or stage2" >&2
        exit 2
        ;;
esac
CONFIG="${CONFIG:-${DEFAULT_CONFIG}}"
MIXTURE="${MIXTURE:-${DEFAULT_MIXTURE}}"

MAX_STEPS=$(sed -n -E 's/^max_steps *= *([0-9_]+).*$/\1/p' "${CONFIG}" | head -n 1)
for override in "${OVERRIDES[@]}"; do
    case "${override}" in
        --train.max_steps=*) MAX_STEPS="${override#--train.max_steps=}" ;;
    esac
done
MAX_STEPS="${MAX_STEPS//_/}"

LATEST_METADATA="${CHECKPOINT_DIR}/latest/metadata.json"
if [ -n "${MAX_STEPS}" ] && [ -f "${LATEST_METADATA}" ]; then
    DONE_STEP=$(grep -o '"step": *[0-9]*' "${LATEST_METADATA}" | grep -o '[0-9]*$' || true)
    if [ -n "${DONE_STEP}" ] && [ "${DONE_STEP}" -ge "${MAX_STEPS}" ]; then
        echo "${STAGE} is at step ${DONE_STEP} >= max_steps ${MAX_STEPS}: nothing to train"
        exit 0
    fi
fi

if [ ! -e "${CHECKPOINT_DIR}/latest" ] && [ ! -f "${LOAD_PATH}/.metadata" ]; then
    echo "No checkpoint to resume in ${CHECKPOINT_DIR} and none to load at ${LOAD_PATH}" >&2
    QUEUE=$(squeue -h -u "${USER}" -t PENDING -o "%i %E" || true)
    CHAIN=" ${SLURM_JOB_ID} "
    GREW=1
    while [ "${GREW}" -eq 1 ]; do
        GREW=0
        while read -r JOB DEPENDENCY; do
            JOB="${JOB%%_*}"
            if [[ ! "${JOB}" =~ ^[0-9]+$ ]] || [[ "${CHAIN}" == *" ${JOB} "* ]]; then
                continue
            fi
            for UPSTREAM in $(grep -oE '[0-9]+' <<< "${DEPENDENCY}" || true); do
                if [[ "${CHAIN}" == *" ${UPSTREAM} "* ]]; then
                    CHAIN+="${JOB} "
                    GREW=1
                    break
                fi
            done
        done <<< "${QUEUE}"
    done
    DEPENDENTS="${CHAIN/ ${SLURM_JOB_ID} /}"
    if [ -n "${DEPENDENTS// /}" ]; then
        echo "Cancelling the pending jobs chained after ${SLURM_JOB_ID}: ${DEPENDENTS}" >&2
        scancel ${DEPENDENTS}
    fi
    exit 1
fi

EVAL_ARGS=()
if [ -n "${EVAL_TASKS:-}" ]; then
    EVAL_ARGS=(
        --eval-tasks "${EVAL_TASKS}"
        --eval-output "${EVAL_OUTPUT:?EVAL_OUTPUT is required with EVAL_TASKS}"
        --eval-command "bash ${EXAMPLE}/scripts/submit_eval.sh {step} {config} {checkpoint} {tasks} {output} {overrides}"
    )
fi

export MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
export MASTER_PORT=$(comm -23 <(seq 15000 20000 | sort) \
    <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1)

IB_IFNAME=$(ip -br addr | awk '/^ib[0-9]+\s+UP\s+[0-9]/ {print $1; exit}')
IB_IFNAME="${IB_IFNAME:-ib0}"

export NCCL_SOCKET_IFNAME="${IB_IFNAME}"
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=2
export NCCL_IB_GID_INDEX=3

export GLOO_SOCKET_IFNAME="${IB_IFNAME}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MALLOC_MMAP_THRESHOLD_=1048576
export MALLOC_TRIM_THRESHOLD_=4194304
export KEMPNERFORGE_SHUTDOWN_LEAD_SEC="${KEMPNERFORGE_SHUTDOWN_LEAD_SEC:-300}"

echo "=== Image understanding ${STAGE} ==="
echo "Job ID:       ${SLURM_JOB_ID} (restart ${SLURM_RESTART_COUNT:-0})"
echo "Nodes:        ${SLURM_NNODES} (${SLURM_JOB_NODELIST})"
echo "Master:       ${MASTER_ADDR}:${MASTER_PORT}"
echo "IB interface: ${IB_IFNAME}"
echo "Config:       ${CONFIG}"
echo "Mixture:      ${MIXTURE}"
echo "Checkpoints:  ${CHECKPOINT_DIR}"
echo "Load path:    ${LOAD_PATH}"
echo "Overrides:    ${OVERRIDES[*]}"
echo "OMP threads:  ${OMP_NUM_THREADS}"
echo "====================================="

srun --kill-on-bad-exit=1 \
    uv run python "${EXAMPLE}/train.py" "${CONFIG}" --mixture="${MIXTURE}" \
    --checkpoint.dir="${CHECKPOINT_DIR}" --checkpoint.load_path="${LOAD_PATH}" \
    "${EVAL_ARGS[@]}" "${OVERRIDES[@]}"
