"""Rebuild sorted neighbours, direction harmonics and radial addresses on every call."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from flag_gems.utils import libentry


@libentry(cache_binding=True)
@triton.jit
def tile_neighbors(
    XYZ,
    Z,
    NT: tl.constexpr,
    V,
    ORDER,
    COUNT,
    U,
    DELTA,
    W,
    KEY,
    WP,
    PAIR,
    ALERT,
    M,
    RC: tl.constexpr,
    EPS: tl.constexpr,
    STEP: tl.constexpr,
    NB: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    STEPS: tl.constexpr,
    SYM: tl.constexpr,
    PACK: tl.constexpr,
    CROSS: tl.constexpr,
):
    E = M * N
    for p in range(tl.program_id(0), M // R, tl.num_programs(0)):
        t = p
        lane = tl.arange(0, T)
        e = p * T + lane
        j = lane % N
        start = lane - j
        # For each perfect matching, adjacent blocks form a complete bipartite graph.
        block = p // (N // R)
        if CROSS:
            peer = block ^ 1
        else:
            peer = block
        idx = peer * N + tl.arange(0, N)
        row = p * R + tl.arange(0, R)
        x = tl.load(XYZ + idx)
        y = tl.load(XYZ + M + idx)
        z = tl.load(XYZ + 2 * M + idx)
        types = tl.load(Z + idx)
        ox = tl.load(XYZ + row)
        oy = tl.load(XYZ + M + row)
        oz = tl.load(XYZ + 2 * M + row)
        src = tl.load(Z + row)
        a = tl.reshape(x[None, :] - ox[:, None], (T,))
        b = tl.reshape(y[None, :] - oy[:, None], (T,))
        c = tl.reshape(z[None, :] - oz[:, None], (T,))
        pairs = tl.reshape(src[:, None] * NT + types[None, :], (T,))
        if PACK < 32:
            # Packed small systems are strictly isolated. Zero cross-frame vectors
            # so their angular adjoints and pair contributions are both zero.
            allowed = ((p % 2) * R + lane // N) // PACK == j // PACK
            a = tl.where(allowed, a, 0.0)
            b = tl.where(allowed, b, 0.0)
            c = tl.where(allowed, c, 0.0)
        rr = a * a + b * b + c * c
        if CROSS:
            tl.store(ALERT + p, tl.sum(tl.where(rr < 0.25, 1.0, 0.0), axis=0))
        else:
            tl.store(ALERT + p, tl.sum(tl.where(rr < 0.25, 1.0, 0.0), axis=0) - R * (33 - PACK))
        u = tl.where((rr > 0.0) & (rr < RC * RC), 1.0, 0.0)
        pref = tl.reshape(tl.trans(tl.cumsum(tl.trans(tl.reshape(u, (R, N))), 0)), (R * N,))
        count = tl.sum(tl.reshape(u, (R, N)), 1).to(tl.int32)
        tl.store(COUNT + t * R + tl.arange(0, R), count)
        cnt = tl.gather(pref, start + N - 1, axis=0).to(tl.int32)
        live = j < cnt
        target = tl.where(live, j + 1, j - cnt + 1)
        pos = tl.full((R * N,), 0, tl.int32)
        for k in tl.static_range(STEPS):
            jump = N >> k + 1
            probe = pos + jump
            value = tl.gather(pref, start + probe - 1, axis=0).to(tl.int32)
            seen = tl.where(live, value, probe - value)
            pos = tl.where(seen < target, probe, pos)
        rank = pref.to(tl.int32)
        dest = tl.where(u > 0.0, rank - 1, cnt + j - rank)
        take = start + pos
        tl.store(ORDER + e, p * T + start + dest)
        ax = tl.gather(a, take, axis=0)
        ay = tl.gather(b, take, axis=0)
        az = tl.gather(c, take, axis=0)
        tl.store(V + e, ax)
        tl.store(V + E + e, ay)
        tl.store(V + 2 * E + e, az)
        pi = tl.gather(pairs.to(tl.float32), take, axis=0).to(tl.int32)
        raw = ax * ax + ay * ay + az * az
        valid = (raw > 0.0) & (raw < RC * RC)
        rho = tl.sqrt(tl.where(valid, raw, 1.0) + EPS)
        x = tl.where(valid, ax / rho, 0.0)
        y = tl.where(valid, ay / rho, 0.0)
        z = tl.where(valid, az / rho, 0.0)
        r = x * x + y * y + z * z
        h = tl.maximum(0.0, tl.minimum((RC - rho) / RC, 1.0))
        t = 1.0 - h
        slope = -280.0 / RC * (h * h * h) * (t * t * t * t)
        if SYM:
            if CROSS:
                # The lower-numbered tile writes all its radii. The paired tile
                # only needs the transposed map into those same unordered slots.
                unsorted = (p % 2) * T + take
                pair = tl.where(block % 2 == 0, unsorted, (unsorted % 32) * 32 + unsorted // 32)
                tl.store(KEY + e, pi * 1024 + pair)
                if block % 2 == 0:
                    dist = tl.sqrt(tl.where(rr > 0.0, rr, 1.0) + EPS)
                    slot = (block // 2) * 1024 + (p % 2) * T + lane
                    tl.store(DELTA + slot, tl.where((rr > 0.0) & (rr < RC * RC), dist, 0.0))
            else:
                local = p * T % 1024
                pk = tl.load(PAIR + local + lane)
                pair = tl.gather(pk.to(tl.float32), take, axis=0).to(tl.int32)

                tl.store(KEY + e, pi * 512 + pair)
                slot = tl.arange(0, T // 2)
                rrid = tl.load(PAIR + 1024 + (p * (T // 2)) % 512 + slot) % T
                rsq = tl.gather(rr, rrid, axis=0)
                dist = tl.sqrt(tl.where((rsq > 0.0) & (rsq < RC * RC), rsq, 1.0) + EPS)
                tl.store(
                    DELTA + p * (T // 2) + slot, tl.where((rsq > 0.0) & (rsq < RC * RC), dist, 0.0)
                )
        else:
            k = tl.minimum(tl.floor(rho / STEP).to(tl.int32), NB - 1)
            tl.store(KEY + e, pi * NB + k)
            tl.store(DELTA + e, rho - k.to(tl.float32) * STEP)
        win = h * h * h * h * (1.0 + t * (4.0 + t * (10.0 + t * (20.0 + 35.0 * t))))
        tl.store(W + e, tl.where(valid, win, 0.0))
        safe_p = tl.where(valid, slope, 0.0)
        tl.store(WP + e, safe_p)
        den = tl.where(valid, win, 0.0)
        tl.store(WP + E + e, safe_p / tl.where(den > 0.0, den, 1.0))
        vm = tl.where(valid, 1.0, 0.0)
        total = tl.full((16, T), 0.0, tl.float32)
        total = tle.dsa.insert_slice(total, vm[None, :], (0, 0), (1, T), (1, 1))
        total = tle.dsa.insert_slice(total, x[None, :], (1, 0), (1, T), (1, 1))
        total = tle.dsa.insert_slice(total, y[None, :], (2, 0), (1, T), (1, 1))
        total = tle.dsa.insert_slice(total, z[None, :], (3, 0), (1, T), (1, 1))
        total = tle.dsa.insert_slice(
            total, (x * 1.7320508075688772 * y)[None, :], (4, 0), (1, T), (1, 1)
        )
        total = tle.dsa.insert_slice(
            total, (y * 1.7320508075688772 * z)[None, :], (5, 0), (1, T), (1, 1)
        )
        total = tle.dsa.insert_slice(
            total, ((z * 3.0 * z - r) * 0.5)[None, :], (6, 0), (1, T), (1, 1)
        )
        total = tle.dsa.insert_slice(
            total, (x * 1.7320508075688772 * z)[None, :], (7, 0), (1, T), (1, 1)
        )
        total = tle.dsa.insert_slice(
            total, ((x * x - y * y) * 0.8660254037844386)[None, :], (8, 0), (1, T), (1, 1)
        )
        total = tle.dsa.insert_slice(
            total, (y * 0.7905694150420949 * (x * 3.0 * x - y * y))[None, :], (9, 0), (1, T), (1, 1)
        )
        total = tle.dsa.insert_slice(
            total, (x * 3.872983346207417 * y * z)[None, :], (10, 0), (1, T), (1, 1)
        )
        total = tle.dsa.insert_slice(
            total, (y * 0.6123724356957945 * (z * 5.0 * z - r))[None, :], (11, 0), (1, T), (1, 1)
        )
        total = tle.dsa.insert_slice(
            total, (z * 0.5 * (z * 5.0 * z - r * 3.0))[None, :], (12, 0), (1, T), (1, 1)
        )
        total = tle.dsa.insert_slice(
            total, (x * 0.6123724356957945 * (z * 5.0 * z - r))[None, :], (13, 0), (1, T), (1, 1)
        )
        total = tle.dsa.insert_slice(
            total, (z * 1.9364916731037085 * (x * x - y * y))[None, :], (14, 0), (1, T), (1, 1)
        )
        total = tle.dsa.insert_slice(
            total,
            (x * 0.7905694150420949 * (x * x - y * 3.0 * y))[None, :],
            (15, 0),
            (1, T),
            (1, 1),
        )
        tl.store(U + e[:, None] * 16 + tl.arange(0, 16)[None, :], tl.trans(total))
