"""Finite diamond clusters. Candidate slots are lattice neighbors, never cached model outputs."""

from functools import lru_cache
import numpy as np

A = 3.567
RMAX = 6.5
MAX_MOVE = 0.20
SLOTS = 192
FACES = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
BASIS = np.vstack((FACES, FACES + 0.25))
CELLS = {
    8: (1, 1, 1),
    16: (2, 1, 1),
    32: (2, 2, 1),
    64: (2, 2, 2),
    128: (4, 2, 2),
    256: (4, 4, 2),
    512: (4, 4, 4),
    1024: (8, 4, 4),
    2048: (8, 8, 4),
    4096: (8, 8, 8),
    8192: (16, 8, 8),
    16384: (16, 16, 8),
    32768: (16, 16, 16),
    65536: (32, 16, 16),
    131072: (32, 32, 16),
    196608: (32, 32, 24),
    245760: (40, 32, 24),
    262144: (32, 32, 32),
    278528: (34, 32, 32),
    294912: (36, 32, 32),
    311296: (38, 32, 32),
    327680: (40, 32, 32),
    344064: (42, 32, 32),
    360448: (44, 32, 32),
    376832: (46, 32, 32),
    393216: (48, 32, 32),
}


def positions(n):
    grid = np.indices(CELLS[n]).reshape(3, -1).T
    assert grid.shape[0] * 8 == n
    return ((grid[:, None, :] + BASIS) * A).reshape(n, 3).astype("f")


@lru_cache(1)
def stencil():
    # A cell displacement of 3 or larger along any axis exceeds 6.5 Å, even for
    # the closest basis sites. A 0.2 Å displacement on each end cannot add an edge.
    assert A * (3 - 0.75) > RMAX > 6.0 + 2 * MAX_MOVE
    cells = np.indices((5, 5, 5)).reshape(3, -1).T - 2
    candidates = ((cells[:, None, :] + BASIS) * A).reshape(-1, 3)
    tables = []
    offset = np.zeros((8, SLOTS, 3), np.int32)
    site = np.zeros((8, SLOTS), np.int32)
    opposite = np.zeros_like(site)
    for k, r in enumerate(BASIS * A):
        dist = np.linalg.norm(candidates - r, axis=1)
        good = np.flatnonzero((dist > 0.0) & (dist < RMAX))
        ids = good[np.argsort(dist[good], kind="stable")]
        count = len(ids)
        assert count == 190 and count <= SLOTS
        offset[k, :count] = cells[ids // 8]
        site[k, :count] = ids % 8
        site[k, count:] = k
        tables.append({(tuple(cells[item // 8]), item % 8): i for i, item in enumerate(ids)})
    for k in range(8):
        for (delta, b), s in tables[k].items():
            opposite[k, s] = tables[b][tuple(-v for v in delta), k]
    return offset, site, opposite


def segment(n, start, end, *, shape=None):
    """Flat endpoints and reverse slots for a contiguous group of lattice centers."""
    if not (start % 8 == end % 8 == 0 and 0 <= start < end <= n):
        raise ValueError("Segment boundary is not a whole unit cell")
    shift, site, opposite = stencil()
    if shape is None:
        shape = CELLS[n]
    if n != 8 * int(np.prod(shape)) or n * SLOTS >= 2**31:
        raise ValueError("Invalid dimensions or too many lattice sites for int32 indexing")
    stride = np.asarray([8 * shape[1] * shape[2], 8 * shape[2], 8], dtype=np.int32)
    offsets = (shift @ stride + site).astype(np.int32)
    grid = np.stack(np.unravel_index(np.arange(start // 8, end // 8), shape), axis=1).astype("i")
    center = np.arange(start, end, dtype="i").reshape(-1, 8, 1)
    target = (center[:, :1, :] + offsets).astype(np.int32, copy=False)
    valid = np.ones_like(target, dtype=bool)
    for j, dim in enumerate(shape):
        axis = grid[:, j, None, None] + shift[None, :, :, j]
        valid &= (axis >= 0) & (axis < dim)
    target = np.where(valid, target, center)
    live = target != center
    reverse = target * SLOTS + np.where(live, opposite, np.arange(SLOTS, dtype=np.int32))
    # Re-evaluate both directions only when the pair crosses a projection bank.
    upper = live & ((target > center) | (target // 2048 != center // 2048))
    if (
        int(target.max()) >= n
        or min(int(target.min()), int(reverse.min())) < 0
        or int(reverse.max()) >= n * SLOTS
    ):
        raise ArithmeticError("Invalid lattice topology")
    return target.reshape(-1), reverse.reshape(-1), upper.reshape(-1)


def independent_pairs(arr):
    """Spatial tree over the actual input. No lattice identities or static offsets."""
    from scipy.spatial import cKDTree

    assert arr.ndim == 2 and arr.shape[1] == 3 and arr.dtype == np.float32
    pairs = cKDTree(arr).query_pairs(6.00001, output_type="ndarray").astype("i")
    keep = np.empty(len(pairs), dtype=bool)
    min_sq = 1e10
    for start in range(0, len(pairs), 262144):
        sl = slice(start, start + 262144)
        i, j = pairs[sl].T
        d = arr[i] - arr[j]
        r = (d * d).sum(1)
        min_sq = min(min_sq, float(r.min()))
        keep[sl] = r < 36.0
    if min_sq < 0.25:
        raise ValueError(f"Close contact d² = {min_sq}")
    return pairs[keep], min_sq


def count_clusters(coordinates):
    n = coordinates.shape[1]
    total = cross = mx = 0
    mn = n
    mind = 1e10
    for x in coordinates.numpy():
        pairs, d = independent_pairs(x)
        degree = np.bincount(pairs.ravel(), minlength=n)
        mn = min(mn, int(degree.min()))
        mx = max(mx, int(degree.max()))
        cross += int((pairs[:, 0] // 32 != pairs[:, 1] // 32).sum()) * 2
        total += len(pairs) * 2
        mind = min(mind, d)
    return dict(
        edges=total,
        degree_min=mn,
        degree_max=mx,
        degree_mean=total / (len(coordinates) * n),
        cross_edges=cross,
        min_distance_A=mind**0.5,
    )
