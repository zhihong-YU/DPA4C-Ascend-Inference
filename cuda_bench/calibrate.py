"""Measure dense FP32/TF32 GEMM on one H100 for the alternative denominator only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()
    from .env import configure
    from .launch import preflight

    preflight([args.device])
    configure(args.device, "fp32")
    import torch

    # Dense GEMM measures peak arithmetic only, independently of the inference policy.

    torch.manual_seed(42)
    torch.set_num_threads(4)
    measured = []
    for n in (4096, 6144, 8192):
        x, w = [torch.randn((n, n), dtype=torch.float32).cuda() for _ in range(2)]
        ref = x[:64].cpu().double() @ w[:, :64].cpu().double()
        for tf in (False, True, True, False):
            torch.set_float32_matmul_precision("high" if tf else "highest")
            for _ in range(10):
                y = x @ w
            torch.cuda.synchronize()
            start = perf_counter_ns()
            for _ in range(20):
                y = x @ w
            torch.cuda.synchronize()
            ns = perf_counter_ns() - start
            err = float(
                torch.linalg.norm(y[:64, :64].cpu().double() - ref) / torch.linalg.norm(ref)
            )
            if not 0 <= err < (0.005 if tf else 0.00001):
                raise ArithmeticError((n, tf, err))
            measured.append(
                dict(
                    n=n,
                    precision="tf32" if tf else "fp32",
                    steps=20,
                    warmup=10,
                    wall_ns=ns,
                    tflops=40 * n**3 / ns / 1000,
                    relative_l2_pct=100 * err,
                )
            )
    data = dict(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        windows=measured,
    )
    with args.output.open("x") as out:
        json.dump(data, out, indent=2)
        out.write("\n")
    for p in ("fp32", "tf32"):
        print(p, max(m["tflops"] for m in measured if m["precision"] == p))


if __name__ == "__main__":
    main()
