#!/bin/bash
#SBATCH --job-name=kempnerforge
#SBATCH --partition=<partition-name>
#SBATCH --account=<account-name>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%j_%x.out
#SBATCH --error=logs/%j_%x.err
#SBATCH --signal=B:SIGTERM@120

set -euo pipefail

CONFIG="${1:?Usage: launch.sh <config.toml> [overrides...]}"
shift
OVERRIDES=("$@")

NGPUS="${SLURM_GPUS_PER_NODE:-4}"

IB_IFNAME=$(ip -br addr | awk '/^ib[0-9]+\s+UP\s+[0-9]/ {print $1; exit}')
IB_IFNAME="${IB_IFNAME:-ib0}"

export NCCL_SOCKET_IFNAME="${IB_IFNAME}"
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=2
export NCCL_IB_GID_INDEX=3

export GLOO_SOCKET_IFNAME="${IB_IFNAME}"
export MALLOC_MMAP_THRESHOLD_=1048576
export MALLOC_TRIM_THRESHOLD_=4194304
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export KEMPNERFORGE_SHUTDOWN_LEAD_SEC=30

mkdir -p logs

echo "=== KempnerForge Training ==="
echo "Job ID:     ${SLURM_JOB_ID}"
echo "Node:       $(hostname)"
echo "GPUs:       ${NGPUS}"
echo "IB iface:   ${IB_IFNAME}"
echo "Config:     ${CONFIG}"
echo "Overrides:  ${OVERRIDES[*]}"
echo "============================"

uv run torchrun \
    --standalone \
    --nproc_per_node="${NGPUS}" \
    scripts/train.py "${CONFIG}" "${OVERRIDES[@]}" &
launcher=$!
forwarded=0
trap '[ "$forwarded" = 1 ] || { forwarded=1; kill -TERM "${launcher}" 2>/dev/null || true; }' TERM USR1
while true; do
    rc=0
    wait "${launcher}" || rc=$?
    kill -0 "${launcher}" 2>/dev/null || break
done
exit "${rc}"
