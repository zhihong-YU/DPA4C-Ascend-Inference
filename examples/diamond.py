"""Generate a 32-atom isolated example without external structure files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from dpa4c_ascend.data import write_arrays
from lab.lattice import positions


def example(frames=8):
    if frames < 1:
        raise ValueError("Provide a positive frame count")
    rng = np.random.default_rng(1207)
    coords = positions(32)[None] + rng.normal(scale=0.025, size=(frames, 32, 3))
    return {"coord": coords.astype(np.float32), "Z": np.full((frames, 32), 6, dtype=np.int64)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--frames", type=int, default=8)
    opts = p.parse_args()
    write_arrays(opts.output, example(opts.frames))


if __name__ == "__main__":
    main()
