#!/usr/bin/env bash
# Build the unmodified SM90 DeePMD extensions for installs without the optional CUDA ops.
# No file in the upstream source tree is modified.
set -euo pipefail

: "${DEEPMD_TREE:?Set DEEPMD_TREE to the matching DeePMD-kit checkout}"
: "${CUDA_HOME:?Set CUDA_HOME to a CUDA 12.8 toolkit including nvcc}"
root=$(cd "$(dirname "$0")/.." && pwd -P)
src=$(cd "$DEEPMD_TREE/source/op/pt" && pwd -P)
out=${1:-build/cuda}
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
lib=$(python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent.parent)')
abi=$(python -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
[[ $abi == 1 ]] || { echo "This build requires the C++11 ABI" >&2; exit 1; }
[[ -x "$CUDA_HOME/bin/nvcc" ]] || { echo "nvcc missing" >&2; exit 1; }
(cd "$src" && sha256sum --check "$root/scripts/cuda-sources.sha256")



includes=("-I$src" "-I$lib/torch/include" "-I$lib/torch/include/torch/csrc/api/include")
for dir in "$lib"/nvidia/*/include; do
    if [[ -d $dir ]]; then includes+=("-I$dir"); fi
done
compile_unit() {
    local source=$1
    shift
    local name
    name=$(basename "$source" .cu)
    "$CUDA_HOME/bin/nvcc" -std=c++17 --expt-relaxed-constexpr -O3 -arch=sm_90 \
        -Xcompiler=-fPIC -D_GLIBCXX_USE_CXX11_ABI=1 "${includes[@]}" "$@" \
        -c "$source" -o "$out/$name.o"
}

objects=()
for name in dpa4c_graph_compress edge_force_virial; do
    compile_unit "$src/$name.cu"
    objects+=("$out/$name.o")
done
for size in 8 16 32 64 128; do
    name="dpa4c_graph_compress_c$size"
    compile_unit "$src/$name.cu" --use_fast_math
    objects+=("$out/$name.o")
done
compile_unit "$src/graph_fitting.cu"
"${CXX:-g++}" -shared -o "$out/deepmd_ops.so" "${objects[@]}" "$out/graph_fitting.o" \
        "-Wl,-rpath,$lib/torch/lib" "-L$lib/torch/lib" -lc10 -lc10_cuda -ltorch \
        -ltorch_cpu -ltorch_cuda "$lib/nvidia/cuda_runtime/lib/libcudart.so.12" \
        "$lib/nvidia/cublas/lib/libcublas.so.12"
(cd "$out" && sha256sum deepmd_ops.so)
