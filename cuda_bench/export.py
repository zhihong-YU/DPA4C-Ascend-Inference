"""Compile a CUDA target from the measured compressed archive, preserving its tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path


def content(path):
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None or len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Invalid package")
        return {
            k: hashlib.sha256(z.read("model/extra/" + k)).hexdigest()
            for k in ("model.json", "model_def_script.json", "metadata.json")
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--precision", choices=("fp32", "tf32"), required=True)
    args = p.parse_args()
    if args.out.exists() or args.out.suffix != ".pt2":
        raise ValueError("Select a new .pt2 filename")
    from .env import configure

    configure(args.device, args.precision)
    os.environ.update(DP_CUDA_INFER="2", DP_AMP_INFER="0", DP_TRITON_INFER="0")
    import torch

    from .engine import WEIGHTS, file_hash, math_mode

    src = Path(os.environ["PT2"]).resolve()
    if file_hash(src) != WEIGHTS["pt2"]:
        raise ValueError("Unexpected source checkpoint")
    if os.environ.get("DEEPMD_CUDA_OPS"):
        torch.ops.load_library(str(Path(os.environ["DEEPMD_CUDA_OPS"]).resolve()))
    from deepmd.kernels.cuda import edge_force_virial, graph_fitting
    from deepmd.kernels.cuda.dpa4c import canonical
    from deepmd.pt_expt.utils.serialization import (
        deserialize_to_file,
        serialize_from_file,
    )

    for mod in (canonical, graph_fitting, edge_force_virial):
        mod.ensure_registered()
    if not canonical.op_available():
        raise RuntimeError("Missing canonical CUDA op")
    math_mode(args.precision == "tf32")
    torch.manual_seed(42)
    print("Reading the compressed model", flush=True)
    data = serialize_from_file(str(src))
    print("Exporting CUDA graph without compression or retraining", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    deserialize_to_file(str(args.out.resolve()), data, lower_kind="auto")
    a, b = content(src), content(args.out)
    info = dict(
        precision=args.precision,
        level=int(os.environ["DP_CUDA_INFER"]),
        matmul=torch.get_float32_matmul_precision(),
        source_sha256=WEIGHTS["pt2"],
        target_sha256=file_hash(args.out),
        source=a,
        target=b,
    )
    print(info, flush=True)
    if a != b:
        raise RuntimeError("Check serialized model contents")
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
