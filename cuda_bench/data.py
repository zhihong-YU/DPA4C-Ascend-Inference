"""Workload equivalence: input bytes, cutoff graph, common logical model operations."""

from __future__ import annotations

import json
import math
from pathlib import Path

from dpa4c_ascend.data import digest
from lab.cases import make, work


def read(path):
    return json.loads(Path(path).read_text())


def subset(rank, world):
    if world not in (1, 2, 4, 8) or not (0 <= rank < world):
        raise ValueError((rank, world))
    first = int(f"{rank:04b}"[::-1], 2)
    return list(range(first, first + 16 // world))


def parts(spec):
    c = spec["case"]
    if c["kind"] == "fixed":
        return 2 if c["fmt"] == "pt" else 1
    if c["fmt"] == "pt2":
        return 1
    return math.ceil(max(row["edges"] for row in spec["ref"]) / 1_650_000)


def split_sizes(frames, num):
    base, rem = divmod(frames, num)
    return [base + (i < rem) for i in range(num)]


def edge_count(engine, x, t):
    return int(engine.graph(x, t).edge_mask.count_nonzero().item())


def prepare(spec, rank, engine, check=True):
    c = spec["case"]
    fixed = c["kind"] == "fixed"
    ids = subset(rank, 1 << rank.bit_length()) if fixed else [rank]
    x, t, seed = make(c["case"], c["n"], c["frames"], 0 if fixed else rank, engine.elements)
    count = c["frames"] // (16 if fixed else 1)
    sizes = split_sizes(count, parts(spec))
    chunks = []
    checks = []
    for j in ids:
        fr = slice(j * count, (j + 1) * count) if fixed else slice(None)
        a, b = x[fr], t[fr]
        h = digest(a, b)
        ref = spec["ref"][j]
        if h != ref["input_sha256"]:
            raise ValueError(("Input fingerprint mismatch", j, h, ref["input_sha256"]))
        u = a.cuda()
        v = b.cuda()
        batch = list(zip(u.split(sizes), v.split(sizes), strict=True))
        if check:
            e = sum(edge_count(engine, r, s) for r, s in batch)
            flops = work(c["fmt"], c["n"], count, e)
            if abs(e - ref["edges"]) > max(8, ref["edges"] * 1.0e-5):
                raise ValueError(("Graph mismatch", j, e, ref["edges"], flops))
            checks.append(
                dict(
                    shard=j,
                    input_sha256=h,
                    edges=e,
                    flops=flops,
                    frames=count,
                    seed=seed,
                )
            )
        chunks.append(batch)
    return ids, chunks, checks
