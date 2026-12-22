"""Optional out-of-band CPU references for identical FP32 and HF32 validation inputs.

The NPU worker reads only after all measured predictions are complete. Neither
timing nor inference has access to the CPU reference through the model graph.
"""

import argparse
import multiprocessing as mp
import os
from pathlib import Path
import time


def filename(root, fmt, n, rank):
    return root / f"reference-{fmt}-{n}-{rank}.npz"


def generate(lane, count, folder, plans):
    cpus = sorted(os.sched_getaffinity(0))
    # Keep these workers on unused cores on the 640-core benchmark node.
    if len(cpus) == 640 and count <= 8:
        first = (16 // count) * lane * 40 + 34
        os.sched_setaffinity(0, cpus[first : first + 4])
    import numpy as np
    import torch
    from dpa4c_ascend.model import load
    from dpa4c_ascend.metrics import sha256, ARTIFACTS
    from dpa4c_ascend.data import digest
    from dpa4c_ascend.benchmark import output_digest
    from .cases import make
    from .verify import reference

    torch.set_num_threads(4)
    nets = {}
    for n, frames, samples in plans:
        for rank in range(lane, 16, count):
            for fmt in ("pt2", "pt"):
                path = filename(folder, fmt, n, rank)
                if path.exists():
                    continue
                if fmt not in nets:
                    src = os.environ[fmt.upper()]
                    assert sha256(src) == ARTIFACTS[fmt]
                    nets[fmt] = load(src)
                a = nets[fmt]
                x, t, _ = make("diamond", n, frames, rank, a.elements)
                ids = torch.from_numpy(np.linspace(0, frames - 1, samples, dtype=np.int64))
                inp = digest(x[ids], t[ids])
                tick = time.monotonic()
                src = reference(a, x[ids], t[ids])
                result = output_digest(src)
                with path.with_suffix(".partial").open("xb") as stream:
                    np.savez(stream, **src, source=inp, model=ARTIFACTS[fmt], output=result)
                path.with_suffix(".partial").replace(path)
                print(
                    "CPU",
                    fmt,
                    n,
                    rank,
                    inp[:10],
                    result[:10],
                    round(time.monotonic() - tick, 2),
                    flush=True,
                )


def fetch(folder, trial, x, t):
    import numpy as np
    from dpa4c_ascend.data import digest
    from dpa4c_ascend.benchmark import output_digest

    d = trial.info
    f = filename(Path(folder), d["model"], d["n"], d["shard"])
    with np.load(f, allow_pickle=False) as data:
        assert str(data["source"]) == digest(x, t)
        assert str(data["model"]) == d["model_sha256"]
        result = {k: data[k] for k in ("energy", "force", "virial")}
        assert str(data["output"]) == output_digest(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 8), default=4)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    tests = [(32768, 11, 1), (360448, 1, 1)]
    ctx = mp.get_context("spawn")
    tasks = [
        ctx.Process(target=generate, args=(i, args.workers, args.dest, tests))
        for i in range(args.workers)
    ]
    for proc in tasks:
        proc.start()
    for proc in tasks:
        proc.join()
    if any(proc.exitcode != 0 for proc in tasks):
        raise RuntimeError("Failed to generate CPU references")
    assert all(
        filename(args.dest, fmt, n, rank).is_file()
        for fmt in ("pt", "pt2")
        for n, _, _ in tests
        for rank in range(16)
    )
    print("CPU-OK", flush=True)
