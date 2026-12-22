#!/usr/bin/env bash
# One independent launch. For the standalone result run twice on each of four devices.
set -eo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
source "$root/examples/env.sh"
set -u
if (( $# != 3 )); then
    echo "Usage: $0 MODEL DEVICE NEW_REPORT.json" >&2
    exit 2
fi
: "${FIXTURE:?Set FIXTURE to inference_n32.npz}"
python -m dpa4c_ascend benchmark --input "$FIXTURE" --model "$1" \
  --device "$2" --report "$3" --samples --verify
