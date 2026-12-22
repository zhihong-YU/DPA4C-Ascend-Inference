"""Independent 6144-frame measurements, distinct from synchronized scaling tests."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", type=int, default=0, choices=range(8))
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    from dpa4c_ascend.route import FORMAT, PRECISION

    if (spec["case"]["fmt"], spec["case"]["prec"]) != (FORMAT, PRECISION):
        raise ValueError("Use the matching branch configuration")
    c = spec["case"]
    if (c["n"], c["case"], c["kind"], c["frames"]) != (
        32,
        "molecule",
        "per_device",
        6144,
    ):
        raise ValueError("Use the 6144-frame single-device specification")
    prec = "tf32" if c["prec"] == "hf32" else "fp32"
    from .env import configure

    configure(args.device, prec)
    cpus = sorted(os.sched_getaffinity(0))
    stride = max(1, min(12, len(cpus) // 8))
    os.sched_setaffinity(0, cpus[args.device * stride : (args.device + 1) * stride] or cpus)
    import numpy as np
    import torch

    from .data import prepare
    from .engine import KEYS, Engine
    from .worker import call, fingerprint, save

    torch.set_num_threads(4)
    free, total = torch.cuda.mem_get_info()
    if free < 0.90 * total:
        raise RuntimeError("Insufficient free device memory")
    args.out.mkdir(exist_ok=False, parents=True)
    engine = Engine(c["fmt"], prec)
    _, chunks, check = prepare(spec, 0, engine)
    assert abs(check[0]["edges"] - 4735208) < 48 and check[0]["frames"] == 6144
    warmup, steps = (18, 75) if c["fmt"] == "pt" else (60, 1200)
    info = dict(
        engine=engine.meta,
        checks=check,
        device=args.device,
        steps=steps,
        warmup=warmup,
        chunk_frames=[len(x) for x, t in chunks[0]],
    )
    if args.probe:
        x, t = chunks[0][0]
        engine(x, t)
        trace = engine.probe(x, t)
        save(args.out / "matrix.json", trace)
        if trace["cuda_events"] == 0 or (trace["tf32_kernels"] > 0 and prec == "fp32"):
            raise RuntimeError("Unexpected CUDA kernel mix")
        info["profile"] = {k: trace[k] for k in ("cuda_events", "tf32_kernels")}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        y = call(engine, chunks[0])
    torch.cuda.synchronize()
    engine.check()
    durations = []
    for _ in range(steps):
        begin = time.perf_counter_ns()
        y = call(engine, chunks[0])
        torch.cuda.synchronize()
        durations.append(time.perf_counter_ns() - begin)
    engine.check()
    out = {k: v.cpu().numpy() for k, v in zip(KEYS, y, strict=True)}
    if not all(np.isfinite(a).all() for a in out.values()):
        raise ArithmeticError("Non-finite result")
    info.update(
        duration_ns=durations,
        output_sha256=fingerprint(out.values()),
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    np.savez(args.out / "outputs.npz", **out)
    save(args.out / "windows.json", info)
    print(
        c["fmt"],
        prec,
        args.device,
        steps,
        round(sum(durations) / steps * 1e-6, 4),
        "ms",
    )
    (args.out / "PASS").write_text("Complete\n")


if __name__ == "__main__":
    main()
