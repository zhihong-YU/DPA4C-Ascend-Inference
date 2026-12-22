#!/usr/bin/env bash
# Source this file from a dedicated inference shell. Keep device assignment explicit.
# Optionally set DEEPMD_SRC and FLAGGEMS_SRC to directories containing the Python packages.
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    source "${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}" || return 1
fi
export DEVICE=cpu DP_BACKEND=pytorch DP_INTERFACE_PREC=high
export DP_COMPILE_INFER=0 DP_TF32_INFER=0 DP_JIT=0 DP_AMP_INFER=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUM_WORKERS=0
export DP_INTRA_OP_PARALLELISM_THREADS=4 DP_INTER_OP_PARALLELISM_THREADS=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 USE_C_EXTENSION=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
if [[ -n "${DEEPMD_SRC:-}" ]]; then
    export PYTHONPATH="$DEEPMD_SRC${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ -n "${FLAGGEMS_SRC:-}" ]]; then
    export PYTHONPATH="$FLAGGEMS_SRC${PYTHONPATH:+:$PYTHONPATH}"
fi
export REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

