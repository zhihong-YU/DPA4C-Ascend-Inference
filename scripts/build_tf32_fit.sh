#!/usr/bin/env bash
# Relink the seven unmodified objects with a one-line change in the CUDA fitting kernel.
# Use the same pinned source, compiler, headers, CUDA and PyTorch as build_cuda.sh.
set -euo pipefail
: "${DEEPMD_TREE:?Set DEEPMD_TREE to the pinned DeePMD-kit checkout}"
: "${CUDA_HOME:?Set CUDA_HOME to the CUDA 12.8 toolchain}"
root=$(cd "$(dirname "$0")/.." && pwd -P)
src=$(cd "$DEEPMD_TREE/source/op/pt" && pwd -P)
original=$(cd "${1:-build/official}" && pwd -P)
out=${2:-build/tf32-fit}
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
[[ "$out" != "$original" && "$out" != "$src" ]] || { echo "Use a separate output directory" >&2; exit 1; }
(cd "$src" && sha256sum --check "$root/scripts/cuda-sources.sha256")
lib=$(python -c 'from pathlib import Path; import torch; assert torch.compiled_with_cxx11_abi(); print(Path(torch.__file__).resolve().parent.parent)')
objects=()
for name in dpa4c_graph_compress edge_force_virial dpa4c_graph_compress_c{8,16,32,64,128}; do
    file="$original/$name.o"
    [[ -s "$file" ]] || { echo "Run scripts/build_cuda.sh first, missing $file" >&2; exit 1; }
    objects+=("$file")
done
# Refuse to overwrite prior builds or change an upstream checkout.
[[ ! -e "$out/graph_fitting.cu" && ! -e "$out/deepmd_ops.so" ]] || { echo "Choose a fresh output directory" >&2; exit 1; }
cp "$src/graph_fitting.cu" "$out/graph_fitting.cu"
(cd "$out" && patch --batch --fuzz=0 graph_fitting.cu < "$root/scripts/fit.patch" &&
    echo '17ed7f575ae2283ee96ab28f36a9f829f58e67a83c1d60b4934f27ff9333cc70  graph_fitting.cu' | sha256sum -c -)
includes=("-I$src" "-I$lib/torch/include" "-I$lib/torch/include/torch/csrc/api/include")
for dir in "$lib"/nvidia/*/include; do
    if [[ -d $dir ]]; then includes+=("-I$dir"); fi
done
"$CUDA_HOME/bin/nvcc" -std=c++17 --expt-relaxed-constexpr -O3 -arch=sm_90 \
    -Xcompiler=-fPIC -D_GLIBCXX_USE_CXX11_ABI=1 "${includes[@]}" \
    -c "$out/graph_fitting.cu" -o "$out/graph_fitting.o"
"${CXX:-g++}" -shared -o "$out/deepmd_ops.so" "${objects[@]}" "$out/graph_fitting.o" \
    "-Wl,-rpath,$lib/torch/lib" "-L$lib/torch/lib" -lc10 -lc10_cuda -ltorch \
    -ltorch_cpu -ltorch_cuda "$lib/nvidia/cuda_runtime/lib/libcudart.so.12" \
    "$lib/nvidia/cublas/lib/libcublas.so.12"
(cd "$out" && sha256sum graph_fitting.cu graph_fitting.o deepmd_ops.so)
