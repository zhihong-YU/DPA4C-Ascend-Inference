"""Non-periodic systems. One seed per shard, identical between formats and precisions."""

import os

import numpy as np
import torch

from dpa4c_ascend.data import inputs


def seeds32(elements):
    with np.load(os.environ["FIXTURE"], allow_pickle=False) as d:
        select = (d["charge_spin"] == [0, 1]).all(1)
        x, t = inputs({"coord": d["coord"][select], "Z": d["Z"][select]}, elements)
    assert len(x) == 11
    return x, t


def seeds16(elements):
    with np.load(os.environ.get("FIXTURE16", "ops/seed16.npz"), allow_pickle=False) as d:
        select = (d["charge_spin"] == [0, 1]).all(1)
        x = d["coord"][select].astype("f")
        t = d["atype"][select].astype("int64")
    from ase.data import chemical_symbols

    assert len(x) == 23 and all(elements[i] == chemical_symbols[i + 1] for i in np.unique(t))
    return x, t


def diamond(n, elements):
    """Finite diamond C cluster formed from conventional cubic cells, without images."""
    from .lattice import positions

    return positions(n)[None, :, :], np.full((1, n), elements.index("C"), dtype=np.int64)


def cluster(n, elements):
    """Build a finite molecular stack, aligning successive facing atoms at a 2.5 Å gap."""
    assert n >= 64 and n % 32 == 0
    x, t = seeds32(elements)
    frames = []
    z = []
    for i in range(len(x)):
        pos = np.zeros(3)
        row = []
        kind = []
        for j in range(n // 32):
            idx = (i + 5 * j) % len(x)
            r = x[idx].astype("d")
            r = r[:, np.argsort(np.ptp(r, axis=0))]
            r = r - r[np.argmin(r[:, 0])] + pos
            row.append(r)
            kind.append(t[idx])
            pos = r[np.argmax(r[:, 0])] + [2.5, 0, 0]
        frames.append(np.vstack(row))
        z.append(np.hstack(kind))
    return np.array(frames, dtype="f"), np.array(z, dtype="int64")


def make(case, n, frames, shard, elements):
    if case == "molecule":
        if n == 16:
            x, t = seeds16(elements)
        elif n == 32:
            x, t = seeds32(elements)
        else:
            x, t = cluster(n, elements)
        # The 16-atom seeds include a short H-H separation. Keep all seeded frames in range.
        sigma = 0.02 if n == 16 else 0.05
    elif case == "diamond":
        x, t = diamond(n, elements)
        sigma = 0.025
    else:
        raise ValueError(case)
    seed = 1207 + shard * 100003
    ids = np.arange(frames) % len(x)
    noise = torch.randn(
        (frames, n, 3), dtype=torch.float32, generator=torch.Generator().manual_seed(seed)
    )
    return torch.from_numpy(x[ids]) + noise * sigma, torch.from_numpy(t[ids]), seed


def neighbors(x):
    n = x.shape[1]
    if n > 1024:
        from .lattice import count_clusters

        return count_clusters(x)
    total = cross = mx = 0
    mn = n
    mind = 9999.0
    ids = torch.arange(n) // 32
    off = ids[:, None] != ids[None, :]
    diag = torch.eye(n, dtype=torch.bool)
    for a in x.split(max(1, 524288 // (n * n))):
        delta = a[:, None, :, :] - a[:, :, None, :]
        d2 = (delta * delta).sum(-1)
        d2.masked_fill_(diag, torch.inf)
        mind = min(mind, float(d2.min()))
        hit = d2 < 36.0
        degree = hit.sum(-1)
        total += int(degree.sum())
        mx = max(mx, int(degree.max()))
        mn = min(mn, int(degree.min()))
        if n > 32:
            cross += int((hit & off).sum())
    if mind < 0.25 or (n > 32 and not cross):
        raise ValueError((mind, cross))
    return dict(
        edges=total,
        degree_min=mn,
        degree_max=mx,
        degree_mean=total / (len(x) * n),
        cross_edges=cross,
        min_distance_A=mind**0.5,
    )


def work(fmt, n, frames, e):
    # Exact sum over the classified ATen operations, see lab.ledger
    return frames * (n * (2066134 + 8 * n) - 10) + e * {"pt": 235347, "pt2": 8167}[fmt] - 1
