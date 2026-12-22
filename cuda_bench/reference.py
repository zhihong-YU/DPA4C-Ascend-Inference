"""Compute CPU FP32 full E/F/V references on the sampled input frames once per format."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("specs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("cpu"))
    args = p.parse_args()
    from .env import configure

    configure("", "fp32")
    import numpy as np
    import torch

    from dpa4c_ascend.data import digest
    from dpa4c_ascend.model import load
    from lab.cases import make
    from lab.verify import reference

    from .engine import WEIGHTS, file_hash

    torch.set_num_threads(4)
    if torch.cuda.is_available():
        raise RuntimeError("Use CPU only for references")
    args.out.mkdir(parents=True, exist_ok=True)
    model = None
    active = None
    for spec in args.specs:
        d = json.loads(spec.read_text())
        from dpa4c_ascend.route import FORMAT, PRECISION

        if (d["case"]["fmt"], d["case"]["prec"]) != (FORMAT, PRECISION):
            raise ValueError("Use the matching branch configuration")
        c = d["case"]
        fmt = c["fmt"]
        if c["kind"] == "fixed":
            continue
        name = d["tag"].rsplit("_", 1)[0]
        target = args.out / (name + "-" + fmt + ".npz")
        if target.exists():
            continue
        if fmt != active:
            path = Path(os.environ[fmt.upper()])
            if file_hash(path) != WEIGHTS[fmt]:
                raise ValueError("Unexpected checkpoint")
            model = load(path)
            active = fmt
        x, t, _ = make(c["case"], c["n"], c["frames"], 0, model.elements)
        if digest(x, t) != d["ref"][0]["input_sha256"]:
            raise ValueError(f"Input mismatch: {name}")
        ids = np.linspace(0, len(x) - 1, min(d["check"], len(x)), dtype=np.int64)
        ref = reference(model, x[ids], t[ids])
        if not all(np.isfinite(a).all() for a in ref.values()):
            raise ArithmeticError(name)
        tmp = target.with_suffix(".tmp.npz")
        np.savez(tmp, ids=ids, model_sha256=WEIGHTS[fmt], input_sha256=digest(x, t), **ref)
        tmp.replace(target)
        print(
            "CPU",
            name,
            fmt,
            len(ids),
            [float(np.mean(np.abs(a))) for a in ref.values()],
            flush=True,
        )


if __name__ == "__main__":
    main()
