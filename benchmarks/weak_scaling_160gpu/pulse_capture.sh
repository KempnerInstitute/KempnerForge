#!/bin/bash
set -uo pipefail

USAGE="usage: pulse_capture.sh <name> <pulse_dir> [snapshots] [interval_s]"
NAME="${1:?$USAGE}"
PULSE_DIR="${2:?$USAGE}"
SNAPS="${3:-3}"
INTERVAL="${4:-20}"
KP="${KEMPNERPULSE:-$(command -v kempnerpulse || echo "${HOME:-}/.local/bin/kempnerpulse")}"

if [ ! -f "$KP" ] || [ ! -x "$KP" ]; then
    echo "[pulse] kempnerpulse not found at $KP (set KEMPNERPULSE, or put it on PATH or in ~/.local/bin): no telemetry for $NAME" >&2
    exit 0
fi

mkdir -p "$PULSE_DIR"
HOST=${SLURMD_NODENAME:-$(hostname -s 2>/dev/null)}
HOST=${HOST//_/-}
HOST=${HOST:-unknown}
ok=0
for s in $(seq 1 "$SNAPS"); do
    CSV="$PULSE_DIR/${NAME}_${HOST}_s${s}.csv"
    if "$KP" --once --export --show-all --backend dcgm > "$CSV" && [ -s "$CSV" ]; then
        ok=$((ok + 1))
    else
        rm -f "$CSV"
        echo "[pulse] snapshot $s of $NAME on $HOST failed or was empty" >&2
    fi
    if [ "$s" -lt "$SNAPS" ]; then
        sleep "$INTERVAL"
    fi
done
echo "[pulse] $ok of $SNAPS snapshot(s) of $NAME on $HOST in $PULSE_DIR" >&2
