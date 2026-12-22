"""Paired, same-device .pt control using only the upstream DP_CUDA_INFER switch."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--level", type=int, choices=(0, 2), required=True)
    p.add_argument("--device", type=int, choices=range(8), default=0)
    args = p.parse_args()
    spec = json.loads(args.spec.read_text())
    cfg = spec["case"]
    if (cfg["fmt"], cfg["case"], cfg["n"], cfg["frames"]) != (
        "pt",
        "molecule",
        32,
        6144,
    ):
        raise ValueError("Use the uncompressed .pt reference workload")
    precision = "tf32" if cfg["prec"] == "hf32" else "fp32"
    from .env import configure

    configure(args.device, precision)
    os.environ["DP_CUDA_INFER"] = str(args.level)
    import numpy as np
    import torch
    from .engine import (
        WEIGHTS,
        KEYS,
        math_mode,
        register_cuda,
        file_hash,
        check_fitting,
        upstream_ops,
    )
    from .worker import save, call, fingerprint
    from lab.cases import make
    from dpa4c_ascend.data import digest

    args.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    info = register_cuda() if args.level else {}
    from deepmd.infer import DeepPot
    from deepmd.kernels.utils import cuda_infer_level

    math_mode(precision == "tf32")
    path = os.environ["PT"]
    if file_hash(path) != WEIGHTS["pt"] or cuda_infer_level() != args.level:
        raise ValueError("Wrong .pt or CUDA policy")
    dp = DeepPot(path, auto_batch_size=False)
    m = dp.deep_eval._dpmodel.eval()
    if m.atomic_model.descriptor.compress:
        raise ValueError("Expected the original uncompressed .pt")
    math_mode(precision == "tf32")
    x, z, _ = make("molecule", 32, 6144, 0, dp.get_type_map())
    if digest(x, z) != spec["ref"][0]["input_sha256"]:
        raise ValueError("Fixture mismatch")
    groups = list(zip(x.cuda().split(2048), z.cuda().split(2048), strict=True))

    def forward(u, t):
        q = m(u, t)
        return tuple(
            q[k].detach().reshape(len(u), *s)
            for k, s in zip(KEYS, [(), (32, 3), (3, 3)], strict=True)
        )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    warmup, steps = 18, 75
    for _ in range(warmup):
        y = call(forward, groups)
    torch.cuda.synchronize()
    timings = []
    for _ in range(steps):
        start = time.perf_counter_ns()
        y = call(forward, groups)
        torch.cuda.synchronize()
        timings.append(time.perf_counter_ns() - start)
    outputs = {k: value.cpu().numpy() for k, value in zip(KEYS, y, strict=True)}
    if not all(len(v) == 6144 and np.isfinite(v).all() for v in outputs.values()):
        raise ValueError("Bad predictions")
    info.update(
        level=args.level,
        device=args.device,
        precision=precision,
        math=torch.get_float32_matmul_precision(),
        model_sha256=WEIGHTS["pt"],
        input_sha256=digest(x, z),
        output_sha256=fingerprint(outputs.values()),
        warmup=warmup,
        steps=steps,
        duration_ns=timings,
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        forward(*groups[0])
        torch.cuda.synchronize()
    names = [e.name for e in profile.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    info.update(
        cuda_events=len(names),
        tf32_kernels=sum("tf32" in name.lower() for name in names),
        upstream_ops=upstream_ops(profile),
    )
    if not names or (info["tf32_kernels"] > 0) != (precision == "tf32"):
        raise RuntimeError("Unexpected CUDA trace")
    if args.level:
        check_fitting(info["upstream_ops"])
    elif "deepmd::graph_fitting" in info["upstream_ops"]:
        raise RuntimeError("Unexpected fusion in the level 0 reference")
    np.savez(args.out / "outputs.npz", **outputs)
    save(args.out / "trial.json", info)
    print(
        args.device,
        args.level,
        precision,
        sum(timings) / steps / 1e6,
        info["upstream_ops"],
    )
    (args.out / "PASS").write_text("Complete\n")


if __name__ == "__main__":
    main()
