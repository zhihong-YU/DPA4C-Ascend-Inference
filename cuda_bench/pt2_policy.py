"""Cross-check .pt2 export and runtime policies through the official NumPy API.

This is a diagnostic run only, separate from every measured time window.
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", type=int, default=0, choices=range(8))
    p.add_argument("--export-policy", choices=("fp32", "tf32"), required=True)
    p.add_argument("--runtime-policy", choices=("fp32", "tf32"), required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    spec = json.loads(a.spec.read_text())
    c = spec["case"]
    if (c["fmt"], c["n"], c["frames"]) != ("pt2", 32, 6144):
        raise ValueError("Expected compressed reference workload")
    from .env import configure

    configure(a.device, a.runtime_policy)
    import numpy as np
    import torch
    from .engine import register_cuda, math_mode, file_hash, WEIGHTS
    from .export import content
    from .worker import fingerprint, save
    from dpa4c_ascend.data import digest
    from lab.cases import make

    torch.set_num_threads(4)
    ext = register_cuda()
    math_mode(a.runtime_policy == "tf32")
    from deepmd.infer import DeepPot

    source = Path(os.environ["PT2"])
    target = Path(os.environ["PT2_CUDA_" + a.export_policy.upper()])
    if file_hash(source) != WEIGHTS["pt2"] or content(source) != content(target):
        raise ValueError("Model payload changed")
    dp = DeepPot(str(target), auto_batch_size=False)
    fold = dp.deep_eval._charge_state_fold
    x, z, _ = make("molecule", 32, 6144, 0, dp.get_type_map())
    h = digest(x, z)
    if h != spec["ref"][0]["input_sha256"]:
        raise ValueError("Wrong inputs")
    result = dict(
        export=a.export_policy,
        runtime=a.runtime_policy,
        **ext,
        input_sha256=h,
        model_sha256=WEIGHTS["pt2"],
        cuda_package_sha256=file_hash(target),
        interface="DeepPot.eval",
        initial_condition=fold._applied,
        probes=[],
    )

    def call(n):
        return dp.eval(x[:n].numpy(), None, z[:n].numpy(), mixed_type=True)

    for _ in range(2):
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as trace:
            outputs = call(512)
            torch.cuda.synchronize()
        names = [e.name for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        tf = sum("tf32" in n.lower() for n in names)
        result["probes"].append(
            dict(
                frames=512,
                output_sha256=fingerprint(outputs),
                condition=fold._applied,
                cuda_events=len(names),
                tf32_kernels=tf,
            )
        )
    val = call(6144)
    if len(val) != 3 or not all(len(v) == 6144 and np.isfinite(v).all() for v in val):
        raise ValueError("Invalid EFV values")
    result.update(
        output_sha256=fingerprint(val),
        frames=6144,
        math=torch.get_float32_matmul_precision(),
    )
    # Independently read the four outputs of the archived charge-state subprogram.
    # No manual load_constants call: DeepPot alone owns the model state.
    tables = fold._runner(torch.tensor([[0.0, 1.0]], device="cuda", dtype=torch.float32))
    result["constants"] = [
        dict(name=k, shape=list(q.shape), sha256=fingerprint([q.detach().cpu().numpy()]))
        for k, q in zip(fold._constants, tables, strict=True)
        if k
    ]
    if result["probes"][0]["output_sha256"] != result["probes"][1]["output_sha256"]:
        raise RuntimeError("Stable input produced changing outputs")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save(a.out, result)
    print(
        result["export"],
        result["runtime"],
        result["output_sha256"],
        [q["tf32_kernels"] for q in result["probes"]],
    )


if __name__ == "__main__":
    main()
