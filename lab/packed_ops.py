"""Exact dynamic neighbor compaction, orientation-aware reverse map and edge gradients."""

import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from flag_gems.utils import libentry
from dpa4c_ascend.kernels.forces import _vjp, _pack3


@libentry(cache_binding=True)
@triton.jit
def packed_neighbors(
    XYZ,
    REV,
    ADDR,
    PEER,
    DEG,
    FLAGS,
    RADIUS,
    M,
    N: tl.constexpr,
    S: tl.constexpr,
    STEPS: tl.constexpr,
    EPS: tl.constexpr,
    DIRECT: tl.constexpr,
):
    # REV[i,j] is the address of j's entry in i's compacted list. ADDR addresses REV[j,i].
    # Diagonal lookups point to a zero padded slot. A true overflow is flagged, never accepted.
    j = tl.arange(0, N)
    rank = tl.arange(0, S)
    for row in range(tl.program_id(0), M, tl.num_programs(0)):
        center = row % N
        base = row - center
        idx = base + j
        a = tl.load(XYZ + idx) - tl.load(XYZ + row)
        b = tl.load(XYZ + M + idx) - tl.load(XYZ + M + row)
        c = tl.load(XYZ + 2 * M + idx) - tl.load(XYZ + 2 * M + row)
        rr = a * a + b * b + c * c
        valid = (rr > 0.0) & (rr < 36.0)
        mask = tl.where(valid, 1.0, 0.0)
        count = tl.sum(mask, 0).to(tl.int32)
        bad = tl.sum(tl.where((rr < 0.25) & (j != center), 1.0, 0.0), 0)
        tl.store(FLAGS + row, bad + tl.where(count > S, 1.0, 0.0))
        tl.store(DEG + row, tl.minimum(count, S))
        prefix = tl.cumsum(mask, 0)
        rev = tl.minimum(tl.where(valid, prefix.to(tl.int32) - 1, count), S - 1)
        tl.store(REV + row * N + j, row * S + rev)
        pos = tl.full((S,), 0, tl.int32)
        for k in tl.static_range(STEPS):
            probe = pos + (N >> (k + 1))
            actual = tl.gather(prefix, probe - 1, axis=0).to(tl.int32)
            pos = tl.where(actual <= rank, probe, pos)
        chosen = tl.where(rank < count, pos, center)
        tl.store(PEER + row * S + rank, chosen)
        tl.store(ADDR + row * S + rank, (base + chosen) * N + center)
        if DIRECT:
            d = tl.gather(rr, chosen, axis=0)
            tl.store(RADIUS + row * S + rank, tl.where(chosen > center, tl.sqrt(d + EPS), 0.0))


@libentry(cache_binding=True)
@triton.jit
def packed_geom(
    XYZ,
    Z,
    PEER,
    DEG,
    PART,
    BANK,
    NT: tl.constexpr,
    V,
    COUNT,
    U,
    DELTA,
    W,
    KEY,
    WP,
    M,
    RC: tl.constexpr,
    EPS: tl.constexpr,
    STEP: tl.constexpr,
    NB: tl.constexpr,
    N: tl.constexpr,
    S: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    DIRECT: tl.constexpr,
    GRID: tl.constexpr,
):
    E = M * 32
    for p in range(tl.program_id(0), M // R, tl.num_programs(0)):
        row = p * R + tl.arange(0, R)
        lane = tl.arange(0, T)
        e = p * T + lane
        frame = (p * R) // N
        idx = frame * N + tl.arange(0, N)
        ids = row[:, None] * S + PART * 32 + tl.arange(0, 32)[None, :]
        ox = tl.load(XYZ + row)
        oy = tl.load(XYZ + M + row)
        oz = tl.load(XYZ + 2 * M + row)
        if GRID:
            element = row[:, None] * (S * 3) + PART * (32 * 3) + tl.arange(0, 96)[None, :]
            data = tl.reshape(tl.load(PEER + element), (3 * T,))
            vx = tl.gather(data, lane * 3, axis=0)
            vy = tl.gather(data, lane * 3 + 1, axis=0)
            vz = tl.gather(data, lane * 3 + 2, axis=0)
            pi = tl.full((T,), 0, tl.int32)
        else:
            chosen = tl.reshape(tl.load(PEER + ids), (T,))
            degree = tl.load(DEG + row) - PART * 32
            tl.store(COUNT + row, tl.maximum(0, tl.minimum(32, degree)))
            x = tl.load(XYZ + idx)
            y = tl.load(XYZ + M + idx)
            z = tl.load(XYZ + 2 * M + idx)
            kind = tl.load(Z + idx).to(tl.float32)
            src = tl.load(Z + row)
            vx = tl.gather(x, chosen, axis=0)
            vy = tl.gather(y, chosen, axis=0)
            vz = tl.gather(z, chosen, axis=0)
            pi = tl.reshape(
                tl.reshape(tl.gather(kind, chosen, axis=0).to(tl.int32), (R, 32))
                + src[:, None] * NT,
                (T,),
            )
        ax = tl.reshape(tl.reshape(vx, (R, 32)) - ox[:, None], (T,))
        ay = tl.reshape(tl.reshape(vy, (R, 32)) - oy[:, None], (T,))
        az = tl.reshape(tl.reshape(vz, (R, 32)) - oz[:, None], (T,))
        tl.store(V + e, ax)
        tl.store(V + E + e, ay)
        tl.store(V + 2 * E + e, az)
        raw = ax * ax + ay * ay + az * az
        valid = (raw > 0.0) & (raw < RC * RC)
        if GRID:
            # Slots are ordered by nominal separation. Interior holes are masked below.
            used = tl.where(tl.reshape(valid, (R, 32)), tl.arange(0, 32)[None, :] + 1, 0)
            tl.store(COUNT + row, tl.max(used, 1))
        rho = tl.sqrt(tl.where(valid, raw, 1.0) + EPS)
        x = tl.where(valid, ax / rho, 0.0)
        y = tl.where(valid, ay / rho, 0.0)
        z = tl.where(valid, az / rho, 0.0)
        r = x * x + y * y + z * z
        h = tl.maximum(0.0, tl.minimum((RC - rho) / RC, 1.0))
        t = 1.0 - h
        slope = -280.0 / RC * (h * h * h) * (t * t * t * t)
        if DIRECT:
            tl.store(KEY + e, pi * 1048576 + tl.reshape(tl.load(BANK + ids), (T,)))
        else:
            k = tl.minimum(tl.floor(rho / STEP).to(tl.int32), NB - 1)
            if GRID:
                # Unlike the angular term the scalar spline has the envelope folded in.
                # An inactive slot must select a zero polynomial, even if it lies inside
                # the valid prefix. rho=1 used for safe divisions is not a real radius.
                tl.store(KEY + e, tl.where(valid, k, NB))
                tl.store(DELTA + e, tl.where(valid, rho - k.to(tl.float32) * STEP, 0.0))
            else:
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


@libentry(cache_binding=True)
@triton.jit
def packed_vjp(
    V,
    ORDER,
    DU,
    DX,
    DW,
    Y,
    VIR,
    M,
    SLOPE,
    BASE,
    SIZE,
    PART,
    S: tl.constexpr,
    FLAT: tl.constexpr,
    RC: tl.constexpr,
    EPS: tl.constexpr,
    T: tl.constexpr,
):
    for idx in range(tl.program_id(0), SIZE * 32 // T, tl.num_programs(0)):
        p = BASE * 32 // T + idx
        gx, gy, gz = _vjp(V, ORDER, DU, DX, DW, M * 32, RC, EPS, p, T, BASE * 32, SLOPE, VIR)
        data = _pack3(gx, gy, gz, T)
        # Write sixteen 32-edge groups directly into their final neighbor rows.
        row = p * (T // 32) + tl.arange(0, T // 32)
        dst = row[:, None] * (3 * S) + PART * 96 + tl.arange(0, 96)[None, :]
        if FLAT:
            j = tl.arange(0, T * 3)
            interleaved = tl.gather(tl.reshape(data, (T * 3,)), (j % 3) * T + (j // 3), axis=0)
            tl.store(Y + dst, tl.reshape(interleaved, (T // 32, 96)))
        else:
            tl.store(Y + dst, tl.reshape(tl.trans(data), (T // 32, 96)))


@libentry(cache_binding=True)
@triton.jit
def prepare_radii(
    XYZ,
    PEER,
    RADIUS,
    M,
    N: tl.constexpr,
    S: tl.constexpr,
    EPS: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
):
    for i in range(tl.program_id(0), M // R, tl.num_programs(0)):
        rows = i * R + tl.arange(0, R)
        idx = (i * R // N) * N + tl.arange(0, N)
        chosen = tl.load(PEER + i * T + tl.arange(0, T))
        x = tl.load(XYZ + idx)
        y = tl.load(XYZ + M + idx)
        z = tl.load(XYZ + 2 * M + idx)
        dx = tl.reshape(tl.gather(x, chosen, axis=0), (R, S)) - tl.load(XYZ + rows)[:, None]
        dy = tl.reshape(tl.gather(y, chosen, axis=0), (R, S)) - tl.load(XYZ + M + rows)[:, None]
        dz = tl.reshape(tl.gather(z, chosen, axis=0), (R, S)) - tl.load(XYZ + 2 * M + rows)[:, None]
        d = tl.sqrt(dx * dx + dy * dy + dz * dz + EPS)
        select = tl.reshape(chosen, (R, S)) > (rows % N)[:, None]
        tl.store(RADIUS + i * T + tl.arange(0, T), tl.reshape(tl.where(select, d, 0.0), (T,)))


@libentry(cache_binding=True)
@triton.jit
def swap_rows(REV, TRANS, M, N: tl.constexpr, B: tl.constexpr):
    # Transpose within frames. Neither coordinate nor reverse-rank indexing uses float32.
    for p in range(tl.program_id(0), M * N // (B * B), tl.num_programs(0)):
        frame = p // ((N // B) * (N // B))
        a = (p // (N // B)) % (N // B)
        b = p % (N // B)
        i = tl.arange(0, B)
        addr = frame * (N * N) + i[:, None] * N + i[None, :]
        x = tl.load(REV + addr + a * (B * N) + b * B)
        tl.store(TRANS + addr + b * (B * N) + a * B, tl.trans(x))


@libentry(cache_binding=True)
@triton.jit
def reverse_lookup(TRANS, PEER, INVERSE, M, N: tl.constexpr, S: tl.constexpr, R: tl.constexpr):
    # For each target, the rank of its entry in every source row is contiguous.
    off = tl.arange(0, R)[:, None] * N
    j = tl.arange(0, R * S)
    for p in range(tl.program_id(0), M // R, tl.num_programs(0)):
        # The public Ascend gather accepts only floating-point or int8 data.
        # The caller bounds all stored slot values below 2**24. These casts are exact.
        rev = tl.load(TRANS + p * (R * N) + tl.arange(0, R * N)).to(tl.float32)
        peer = tl.load(PEER + p * (R * S) + j)
        idx = tl.reshape(tl.reshape(peer, (R, S)) + off, (R * S,))
        tl.store(INVERSE + p * (R * S) + j, tl.gather(rev, idx, axis=0).to(tl.int32))


@libentry(cache_binding=True)
@triton.jit
def lattice_radii(
    XYZ,
    DATA,
    UPPER,
    RADIUS,
    DEG,
    M,
    EPS: tl.constexpr,
    DIRECT: tl.constexpr,
    S: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
):
    for i in range(tl.program_id(0), M // R, tl.num_programs(0)):
        rows = i * R + tl.arange(0, R)
        lane = tl.arange(0, T)
        data = tl.load(DATA + i * T * 3 + tl.arange(0, T * 3))
        dx = tl.reshape(tl.gather(data, lane * 3, axis=0), (R, S)) - tl.load(XYZ + rows)[:, None]
        dy = (
            tl.reshape(tl.gather(data, lane * 3 + 1, axis=0), (R, S))
            - tl.load(XYZ + M + rows)[:, None]
        )
        dz = (
            tl.reshape(tl.gather(data, lane * 3 + 2, axis=0), (R, S))
            - tl.load(XYZ + 2 * M + rows)[:, None]
        )
        d = dx * dx + dy * dy + dz * dz
        valid = (d > 0.0) & (d < 36.0)
        tl.store(DEG + rows, tl.sum(tl.where(valid, 1.0, 0.0), 1).to(tl.int32))
        if DIRECT:
            good = tl.reshape(valid, (T,)) & (tl.load(UPPER + i * T + lane) > 0)
            tl.store(RADIUS + i * T + lane, tl.where(good, tl.sqrt(tl.reshape(d, (T,)) + EPS), 0.0))
