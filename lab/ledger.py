"""Classify the dispatch ledger exactly by #structures, centers, candidate pairs, live edges."""

import os
import json
import sys
from pathlib import Path
from fractions import Fraction as Q
from contextlib import nullcontext
from unittest.mock import patch

import torch
from dpa4c_ascend.metrics import LOGICAL_FLOPS, EDGES, ARTIFACTS, sha256
from dpa4c_ascend.model import load
from dpa4c_ascend.reference import _canonical

sys.path.insert(0, str(Path(os.environ["REPO"]) / "tools"))
from recount import Ledger


def solve(rows):
    rows = [list(map(Q, r)) for r in rows]
    for i in range(5):
        j = next(j for j in range(i, len(rows)) if rows[j][i])
        rows[i], rows[j] = rows[j], rows[i]
        rows[i] = [n / rows[i][i] for n in rows[i]]
        for j in range(len(rows)):
            if i != j:
                rows[j] = [a - rows[j][i] * b for a, b in zip(rows[j], rows[i])]
    if any(any(r) for r in rows[5:]):
        raise ArithmeticError(rows[5:])
    assert all(row[-1].denominator == 1 for row in rows[:5])
    return [int(row[-1]) for row in rows[:5]]


def record(art, x, t):
    from deepmd.kernels.cuda.dpa4c import graph_compress as gc

    desc = art.descriptor

    def direct(_table, radius, _step, _maximum, _channels):
        basis = desc.radial_basis.call(radius[:, None])
        hidden = desc.radial_embedding.call_hidden(basis)
        return torch.cat(
            (desc.radial_embedding.call_output(hidden), desc.radial_mode_head(hidden)), -1
        )

    ctx = nullcontext() if art.compressed else patch.object(gc, "_table_lookup", direct)
    scalars = desc._compression_scalars if art.compressed else (1.0, 6.0, 6.0, art.eps, 0.25)
    with ctx, Ledger() as ops:
        prediction, e = _canonical(art, x, t.flatten(), scalars)
    assert all(torch.isfinite(y).all().item() for y in prediction.values())
    return e, dict(ops.data)


def derive(fmt):
    path = Path(os.environ[fmt.upper()])
    assert sha256(path) == ARTIFACTS[fmt]
    art = load(path)
    print(fmt, "elements", art.elements[:18])
    conditions = [
        (1, 16, 3),
        (1, 16, 6),
        (3, 16, 2),
        (3, 32, 3),
        (4, 64, 4),
        (5, 8, 2),
        (4, 24, 4),
        (2, 96, 5),
        (1, 128, 4),
        (1, 256, 6),
        (1, 512, 7),
        (7, 32, 2),
        (8, 16, 2),
    ]
    probes = []
    gen = torch.Generator().manual_seed(801)
    for f, n, width in conditions:
        x = torch.randn(f, n, 3, generator=gen) * width
        t = torch.randint(0, 8, (f, n), generator=gen)
        e, c = record(art, x, t)
        probes.append(([f, n * f, n * n * f, e, 1], c))
    cols = {
        k: solve([row + [c.get(k, 0)] for row, c in probes])
        for k in sorted(set().union(*(c.keys() for row, c in probes)))
    }
    coeff = list(map(sum, zip(*cols.values())))
    print(fmt, "coeffs", coeff)
    full = [6144, 6144 * 32, 6144 * 32 * 32, EDGES, 48]
    fixed = json.loads(Path(os.environ["REPO"], "docs", "operations.json").read_text())[fmt][
        "arithmetic"
    ]
    assert all(sum(i * j for i, j in zip(full, v)) == fixed.get(k, 0) for k, v in cols.items())
    calc = sum(i * j for i, j in zip(full, coeff)) + 47
    print(fmt, "original 6144 fixture", calc, "expected", LOGICAL_FLOPS[fmt])
    assert calc == LOGICAL_FLOPS[fmt]
    return dict(
        coeff=coeff, by_op=cols, probes=[(row, sum(c.values())) for row, c in probes], original=calc
    )


if __name__ == "__main__":
    result = {fmt: derive(fmt) for fmt in ("pt2", "pt")}
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2))
    print("ledger OK")
