"""DPA4C single-device command line."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import write_arrays
from .route import FORMAT, PRECISION, STEPS, WARMUP


def parser():
    root = argparse.ArgumentParser(prog="dpa4c-ascend", description=__doc__)
    sub = root.add_subparsers(dest="action", required=True)
    for name, description in (
        ("predict", "Run inference and save energy, force and virial."),
        ("verify", "Compare all supplied frames with the original CPU implementation."),
        ("benchmark", "Time the 6144-frame EFV fixture on one Ascend device."),
    ):
        cmd = sub.add_parser(name, help=description, description=description)
        cmd.add_argument("--model", type=Path, required=True, help=f"Trusted .{FORMAT} file")
        cmd.add_argument(
            "--input", type=Path, required=True, help="NPZ structures, or source NPZ for benchmark"
        )
        cmd.add_argument("--device", type=int, default=0, help="Visible logical NPU index")
        cmd.add_argument("--precision", choices=(PRECISION,), default=PRECISION)
        if name == "predict":
            cmd.add_argument("--output", type=Path, required=True, help="New prediction .npz")
        else:
            cmd.add_argument("--report", type=Path, help="Save a new JSON file")
            cmd.add_argument(
                "--require-limits", action="store_true", help="Return 2 on any RMSE limit violation"
            )
        if name == "verify":
            cmd.add_argument(
                "--fixture",
                action="store_true",
                help="Expand the 11 neutral frames into the fixed fixture",
            )
        if name == "benchmark":
            cmd.add_argument("--warmup", type=int, default=WARMUP)
            cmd.add_argument("--steps", type=int, default=STEPS)
            cmd.add_argument(
                "--verify", action="store_true", help="Evaluate a CPU reference outside timing"
            )
            cmd.add_argument(
                "--samples", action="store_true", help="Save per-step synchronized durations"
            )
    return root


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.model.suffix != "." + FORMAT:
        p.error(f"This branch takes a .{FORMAT} file at {PRECISION} precision")
    destination = getattr(args, "output", None) or getattr(args, "report", None)
    if destination is not None and destination.exists():
        p.error(f"Refusing to overwrite {destination}")
    if args.action == "predict" and destination.suffix != ".npz":
        p.error("Output must end in .npz")
    if args.action == "benchmark" and (args.warmup < 1 or args.steps < 1):
        p.error("Both --warmup and --steps must be positive")
    from .engine import Predictor

    pred = Predictor(args.model, args.precision, args.device)
    with np.load(args.input, allow_pickle=False) as data:
        if args.action == "predict":
            result = pred.predict(data)
            write_arrays(args.output, result)
            report = dict(
                output=str(args.output),
                frames=len(result["energy"]),
                fallback_frames=len(pred.last_fallback_frames),
            )
        elif args.action == "benchmark":
            from .benchmark import benchmark

            report = benchmark(
                pred,
                data,
                warmup=args.warmup,
                steps=args.steps,
                check=args.verify or args.require_limits,
                include_samples=args.samples,
            )
        else:
            from .benchmark import verify

            report = verify(pred, data, standard=args.fixture)
    report.update(precision=args.precision, format=args.model.suffix[1:])
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if getattr(args, "report", None):
        with args.report.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    if getattr(args, "require_limits", False) and not all(
        r["passed"] for r in report["errors"].values()
    ):
        return 2
    return 0
