"""Launch matching timed runs on an otherwise idle H100 node."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import time
import traceback
from pathlib import Path


def preflight(devices):
    lines = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    info = {}
    for line in lines:
        index, model, mem, util = map(str.strip, line.split(","))
        info[int(index)] = (model, int(mem), int(util))
    for device in devices:
        model, mem, util = info[device]
        if "H100 80GB HBM3" not in model or mem > 512 or util > 5:
            raise RuntimeError(("GPU unavailable", device, model, mem, util))


def run(rank, spec, out, cpu, common, groups, probe, devices):
    try:
        from .env import configure

        configure(devices[rank], "tf32" if spec["case"]["prec"] == "hf32" else "fp32")
        cpus = sorted(os.sched_getaffinity(0))
        size = max(1, min(12, len(cpus) // 8))
        start = devices[rank] * size
        os.sched_setaffinity(0, cpus[start : start + size] or cpus)
        from .worker import run_rank

        run_rank(rank, spec, out, cpu, common, groups, probe)
    except BaseException:
        (out / f"rank{rank}.err").write_text(traceback.format_exc())
        for barrier in [common, *groups.values()]:
            try:
                barrier.abort()
            except Exception:
                pass
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cpu", type=Path, default=Path("cpu"))
    p.add_argument(
        "--probe",
        action="store_true",
        help="Record one matrix-kernel sample before warmup",
    )
    p.add_argument("--smoke", action="store_true", help="Short first/last-output test only")
    p.add_argument("--devices", type=int, default=8, choices=[1, 2, 4, 8])
    p.add_argument("--first-device", type=int, default=0)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run validation without optimization flags")
    if args.first_device < 0 or args.first_device + args.devices > 8:
        raise ValueError("Select up to 8 H100 devices in the range 0–7")
    devices = list(range(args.first_device, args.first_device + args.devices))
    for attempt in range(12):
        try:
            preflight(devices)
            break
        except RuntimeError:
            if attempt == 11:
                raise
            # A just-finished process can remain in NVML’s utilization window.
            time.sleep(1)
    spec = json.loads(args.spec.read_text())
    from dpa4c_ascend.route import FORMAT, PRECISION

    if (spec["case"]["fmt"], spec["case"]["prec"]) != (FORMAT, PRECISION):
        raise ValueError("Use the matching branch configuration")
    spec["phases"] = [s for s in spec["phases"] if s["world"] <= args.devices]
    if args.smoke:
        spec["phases"] = [dict(world=args.devices, warmup=1, steps=2)]
    spec.update(smoke=args.smoke, devices=devices, probe=args.probe)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    ctx = mp.get_context("spawn")
    common = ctx.Barrier(len(devices), timeout=2400)
    groups = {n: ctx.Barrier(n, timeout=900) for n in set(s["world"] for s in spec["phases"])}
    workers = [
        ctx.Process(
            target=run,
            args=(r, spec, args.out, args.cpu, common, groups, args.probe, devices),
        )
        for r in range(len(devices))
    ]
    for child in workers:
        child.start()
    while any(child.is_alive() for child in workers):
        for child in workers:
            child.join(timeout=0.2)
        if any(child.exitcode not in (None, 0) for child in workers):
            for barrier in [common, *groups.values()]:
                barrier.abort()
            break
    for child in workers:
        child.join()
    failures = [child.exitcode for child in workers if child.exitcode]
    if failures:
        raise RuntimeError(("Worker failure", failures))
    if not all(
        json.loads((args.out / f"rank{r}.json").read_text())["complete"]
        for r in range(len(devices))
    ):
        raise RuntimeError("Missing rank")
    (args.out / ("SMOKE" if args.smoke else "PASS")).write_text(
        "All processes finished. See rank files for errors and timings.\n"
    )
    print("COMPLETE", spec["tag"], flush=True)


if __name__ == "__main__":
    main()
