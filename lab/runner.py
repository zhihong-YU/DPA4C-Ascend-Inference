"""Run a reproducible Ascend benchmark on an otherwise idle host, with the 0.1.0 library available."""

from __future__ import annotations

import argparse
import hashlib
import os
import json
import re
import subprocess
from pathlib import Path

from dpa4c_ascend.metrics import ARTIFACTS as WEIGHTS
from dpa4c_ascend.route import FORMAT, PRECISION

FIXTURES = {
    "FIXTURE16": "9332345715a125c7aa79381332eb1a7f7042a297c7945eb260e2c377bb554d8a",
    "FIXTURE": "134ff359a7b302200eae1af82136fc451f07843766879cbd3cc09d1e7b769776",
}


def preflight(cfg, required):
    if not __debug__:
        raise RuntimeError("Run benchmarks without -O")
    fmt = cfg["case"]["fmt"]
    if (fmt, cfg["case"]["prec"]) != (FORMAT, PRECISION):
        raise ValueError("Use the matching branch configuration")
    path = Path(os.environ[fmt.upper()])
    with path.open("rb") as fin:
        if hashlib.file_digest(fin, "sha256").hexdigest() != WEIGHTS[fmt]:
            raise ValueError("The checkpoint is different from the one used for the FLOP count")
    if cfg["case"]["case"] == "molecule":
        key = "FIXTURE16" if cfg["case"]["n"] == 16 else "FIXTURE"
        if not Path(os.environ.get(key, "")).is_file():
            raise FileNotFoundError(f"Set {key} to the matching source NPZ")
        with Path(os.environ[key]).open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != FIXTURES[key]:
                raise ValueError(f"Use the original file for {key} to reproduce these benchmarks")
    output = subprocess.run(["npu-smi", "info"], check=True, text=True, capture_output=True).stdout
    available = {
        int(k) for k in re.findall(r"\|\s*[01]\s+(\d+)\s*\|\s*[0-9A-Fa-f:]{10}\.[0-9]\s*\|", output)
    }
    if not set(required) <= available:
        raise RuntimeError("Cannot confirm all requested card IDs in npu-smi")
    busy = re.findall(r"\|\s*(\d+)\s+([01])\s*\|\s*\d+\s*\|", output)
    used = {int(x) * 2 + int(y) for x, y in busy}
    if set(required) & used:
        raise RuntimeError(f"Requested NPU in use: {sorted(set(required) & used)}")
    if os.environ.get("PYTORCH_NPU_ALLOC_CONF") != "expandable_segments:False":
        raise RuntimeError(
            "Use the supplied environment or set PYTORCH_NPU_ALLOC_CONF=expandable_segments:False."
        )


def run_case(src, dest, tag, limit):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", tag):
        raise ValueError("Run name must use only letters, digits, '_' and '-'")
    cfg = json.loads(src.read_text())
    strong = "worlds" in cfg
    if strong:
        cfg["worlds"] = [w for w in cfg["worlds"] if w <= limit]
    cards = list(range(limit))
    if not strong:
        cfg["cards"] = cards
        cfg["phases"] = [p for p in cfg["phases"] if p["world"] <= limit]
    preflight(cfg, cards)
    (dest / "runs").mkdir(parents=True, exist_ok=True)
    (dest / "ops").mkdir(exist_ok=True)
    if (dest / "runs" / tag).exists():
        raise FileExistsError(tag)
    with (dest / "ops" / (tag + ".json")).open("x") as f:
        json.dump(cfg, f, indent=2)
    if not __debug__:
        raise RuntimeError("Assertions are required")
    os.chdir(dest)
    if strong:
        from .strong import main, summarize

        main(tag)
        print(json.dumps(summarize(Path("runs", tag)), indent=2))
    else:
        from .group import run
        from .report import inspect, display

        run(tag)
        display(inspect(Path("runs", tag)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("--out", default="measurements", type=Path)
    p.add_argument("--name")
    p.add_argument("--devices", type=int, choices=[1, 2, 4, 8, 16], default=1)
    args = p.parse_args()
    for k in ("FIXTURE", "FIXTURE16", "PT", "PT2", "REPO"):
        if k in os.environ:
            os.environ[k] = str(Path(os.environ[k]).expanduser().resolve())
    run_case(args.config.resolve(), args.out.resolve(), args.name or args.config.stem, args.devices)


if __name__ == "__main__":
    main()
