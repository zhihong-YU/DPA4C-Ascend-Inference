"""Set policy before importing torch or DeePMD in each independent worker."""

import os


def configure(device, prec):
    tf = str(int(prec == "tf32"))
    for k in ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"):
        os.environ.pop(k, None)
    os.environ.update(
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        DP_AMP_INFER="0",
        DP_TRITON_INFER="0",
        CUDA_VISIBLE_DEVICES=str(device),
        DP_COMPILE_INFER="0",
        DP_TF32_INFER=tf,
        DP_CUDA_INFER="0" if str(device) == "" else "2",
        DP_JIT="0",
        DP_AMP="0",
        DP_INTRA_OP_PARALLELISM_THREADS="4",
        DP_INTER_OP_PARALLELISM_THREADS="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        ATEN_CPU_CAPABILITY="default",
    )
