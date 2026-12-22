"""Independent DeepPot.eval cross-check, including NumPy graph work and all transfers."""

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
    p.add_argument("--device", type=int, default=0, choices=range(8))
    args = p.parse_args()
    spec = json.loads(args.spec.read_text())
    from dpa4c_ascend.route import FORMAT, PRECISION

    if (spec["case"]["fmt"], spec["case"]["prec"]) != (FORMAT, PRECISION):
        raise ValueError("Use the matching branch configuration")
    c = spec["case"]
    if (c["case"], c["kind"], c["frames"], c["n"]) != (
        "molecule",
        "per_device",
        6144,
        32,
    ):
        raise ValueError("Use the standard 6,144-frame configuration")
    fmt = c["fmt"]
    prec = "tf32" if c["prec"] == "hf32" else "fp32"
    from .env import configure

    configure(args.device, prec)

    import torch
    import numpy as np
    from .engine import register_cuda, upstream_ops, check_fitting

    extension = register_cuda()
    from deepmd.infer import DeepPot
    from lab.cases import make
    from dpa4c_ascend.data import digest
    from .engine import file_hash, WEIGHTS, KEYS, math_mode
    from .data import parts
    from .worker import save, fingerprint

    args.out.mkdir(exist_ok=False, parents=True)
    path = Path(os.environ[fmt.upper()])
    if file_hash(path) != WEIGHTS[fmt]:
        raise ValueError("Model digest mismatch")
    if fmt == "pt2":
        from .export import content

        target = Path(os.environ["PT2_CUDA_" + prec.upper()])
        if content(path) != content(target):
            raise ValueError("Model payload mismatch")
        path = target
    torch.set_num_threads(4)
    math_mode(prec == "tf32")
    dp = DeepPot(str(path), auto_batch_size=False)
    x, t, _ = make(c["case"], 32, 6144, 0, dp.get_type_map())
    h = digest(x, t)
    if h != spec["ref"][0]["input_sha256"]:
        raise ValueError("Input digest mismatch")
    count = parts(spec)
    coords = x.numpy()
    types = t.numpy()
    groups = list(zip(np.split(coords, count), np.split(types, count), strict=True))

    def evaluate(frames):
        outputs = [dp.eval(a, None, b, mixed_type=True) for a, b in frames]
        values = [
            np.concatenate(vals, axis=0) if len(vals) > 1 else vals[0]
            for vals in zip(*outputs, strict=True)
        ]
        if len(values) != 3:
            raise ValueError("Expected energy, force and virial")
        return tuple(
            v.reshape(s) for v, s in zip(values, ((-1,), (-1, 32, 3), (-1, 3, 3)), strict=True)
        )

    print("Warmup", fmt, prec, flush=True)
    for _ in range(5):
        evaluate(groups)
    torch.cuda.synchronize()
    before = torch.get_float32_matmul_precision()
    durations = []
    for _ in range(24):
        start = time.perf_counter_ns()
        y = evaluate(groups)
        torch.cuda.synchronize()
        durations.append(time.perf_counter_ns() - start)
    if any(not np.isfinite(q).all() or len(q) != 6144 for q in y):
        raise RuntimeError("Nonfinite or partial result")
    after = torch.get_float32_matmul_precision()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as p:
        evaluate([(coords[:512], types[:512])])
        torch.cuda.synchronize()
    kernels = [e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    if not kernels:
        raise RuntimeError("No CUDA events")
    trace = dict(
        frames=512,
        cuda_events=len(kernels),
        tf32_kernels=sum("tf32" in name.lower() for name in kernels),
    )
    trace["upstream_ops"] = upstream_ops(p)
    if fmt == "pt":
        check_fitting(trace["upstream_ops"])
    rec = dict(
        **extension,
        cuda_infer=int(os.environ["DP_CUDA_INFER"]),
        fmt=fmt,
        requested=prec,
        math_before=before,
        math_after=after,
        profile=trace,
        warmup=5,
        steps=24,
        model_sha256=WEIGHTS[fmt],
        artifact_sha256=file_hash(path),
        input_sha256=h,
        output_sha256=fingerprint(y),
        chunk_frames=[len(a) for a, b in groups],
        duration_ns=durations,
        interface="DeepPot.eval",
    )
    np.savez(args.out / "outputs.npz", **dict(zip(KEYS, y, strict=True)))
    save(args.out / "control.json", rec)
    print("Done", fmt, prec, trace, round(sum(durations) / len(durations) * 1e-6, 4), "ms")
    (args.out / "PASS").write_text("Complete\n")


if __name__ == "__main__":
    main()
