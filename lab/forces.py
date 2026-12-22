"""Differentiate each ordered edge and accumulate virial before summing atomic forces."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from flag_gems.utils import libentry


from dpa4c_ascend.kernels.forces import _vjp, _force, _pack3


@triton.jit
def _per_frame(u, x, y, z, VIR, b, j: tl.constexpr, PACK: tl.constexpr):
    for k in tl.static_range(32 // PACK):
        lane = tl.arange(0, 1024)
        valid = lane // (PACK * 32) == k
        q = tl.where(valid, u, 0.0)
        off = (b * (32 // PACK) + k) * 9 + j * 3
        tl.store(VIR + off, tl.sum(x * q, 0))
        tl.store(VIR + off + 1, tl.sum(y * q, 0))
        tl.store(VIR + off + 2, tl.sum(z * q, 0))


@triton.jit
def _packed_vjp(
    V,
    ORDER,
    DU,
    DX,
    DW,
    E,
    RC: tl.constexpr,
    EPS: tl.constexpr,
    p,
    T: tl.constexpr,
    lo,
    SLOPE,
    VIR,
    PACK: tl.constexpr,
):
    e = p * T + tl.arange(0, T)
    ax = tl.load(V + e)
    ay = tl.load(V + E + e)
    az = tl.load(V + 2 * E + e)
    raw = ax * ax + ay * ay + az * az
    valid = (raw > 0.0) & (raw < RC * RC)
    rho = tl.sqrt(tl.where(valid, raw, 1.0) + EPS)
    x = tl.where(valid, ax / rho, 0.0)
    y = tl.where(valid, ay / rho, 0.0)
    z = tl.where(valid, az / rho, 0.0)
    r = x * x + y * y + z * z
    slope = tl.load(SLOPE + e)
    r0 = e - lo
    grad = tl.trans(tl.load(DU + r0[:, None] * 16 + tl.arange(0, 16)[None, :]))
    g1 = tl.reshape(tle.dsa.extract_slice(grad, (1, 0), (1, T), (1, 1)), (T,))
    g2 = tl.reshape(tle.dsa.extract_slice(grad, (2, 0), (1, T), (1, 1)), (T,))
    g3 = tl.reshape(tle.dsa.extract_slice(grad, (3, 0), (1, T), (1, 1)), (T,))
    g4 = tl.reshape(tle.dsa.extract_slice(grad, (4, 0), (1, T), (1, 1)), (T,))
    g5 = tl.reshape(tle.dsa.extract_slice(grad, (5, 0), (1, T), (1, 1)), (T,))
    g6 = tl.reshape(tle.dsa.extract_slice(grad, (6, 0), (1, T), (1, 1)), (T,))
    g7 = tl.reshape(tle.dsa.extract_slice(grad, (7, 0), (1, T), (1, 1)), (T,))
    g8 = tl.reshape(tle.dsa.extract_slice(grad, (8, 0), (1, T), (1, 1)), (T,))
    g9 = tl.reshape(tle.dsa.extract_slice(grad, (9, 0), (1, T), (1, 1)), (T,))
    g10 = tl.reshape(tle.dsa.extract_slice(grad, (10, 0), (1, T), (1, 1)), (T,))
    g11 = tl.reshape(tle.dsa.extract_slice(grad, (11, 0), (1, T), (1, 1)), (T,))
    g12 = tl.reshape(tle.dsa.extract_slice(grad, (12, 0), (1, T), (1, 1)), (T,))
    g13 = tl.reshape(tle.dsa.extract_slice(grad, (13, 0), (1, T), (1, 1)), (T,))
    g14 = tl.reshape(tle.dsa.extract_slice(grad, (14, 0), (1, T), (1, 1)), (T,))
    g15 = tl.reshape(tle.dsa.extract_slice(grad, (15, 0), (1, T), (1, 1)), (T,))
    u0 = (
        g1 * 1.0
        + g4 * (y * 1.7320508075688772)
        + g6 * -x
        + g7 * (z * 1.7320508075688772)
        + g8 * (x * 1.7320508075688772)
        + g9 * (6.0 * 0.7905694150420949 * x * y)
        + g10 * (3.872983346207417 * y * z)
        + g11 * (-2.0 * 0.6123724356957945 * x * y)
        + g12 * (-3.0 * x * z)
        + g13 * (0.6123724356957945 * (5.0 * z * z - r - 2.0 * x * x))
        + g14 * (3.872983346207417 * x * z)
        + g15 * (3.0 * 0.7905694150420949 * (x * x - y * y))
    )
    u1 = (
        g2 * 1.0
        + g4 * (x * 1.7320508075688772)
        + g5 * (z * 1.7320508075688772)
        + g6 * -y
        + g8 * (-y * 1.7320508075688772)
        + g9 * (3.0 * 0.7905694150420949 * (x * x - y * y))
        + g10 * (3.872983346207417 * x * z)
        + g11 * (0.6123724356957945 * (5.0 * z * z - r - 2.0 * y * y))
        + g12 * (-3.0 * y * z)
        + g13 * (-2.0 * 0.6123724356957945 * x * y)
        + g14 * (-3.872983346207417 * y * z)
        + g15 * (-6.0 * 0.7905694150420949 * x * y)
    )
    u2 = (
        g3 * 1.0
        + g5 * (y * 1.7320508075688772)
        + g6 * (z * 2.0)
        + g7 * (x * 1.7320508075688772)
        + g10 * (3.872983346207417 * x * y)
        + g11 * (8.0 * 0.6123724356957945 * y * z)
        + g12 * (4.5 * z * z - 1.5 * r)
        + g13 * (8.0 * 0.6123724356957945 * x * z)
        + g14 * (1.9364916731037085 * (x * x - y * y))
    )
    dr = tl.load(DX + r0) + tl.load(DW + r0) * slope
    proj = dr - (u0 * ax + u1 * ay + u2 * az) / (rho * rho)
    inv = tl.load(ORDER + e) - p * T
    f0 = tl.where(valid, (u0 + proj * ax) / rho, 0.0)
    f1 = tl.where(valid, (u1 + proj * ay) / rho, 0.0)
    f2 = tl.where(valid, (u2 + proj * az) / rho, 0.0)
    _per_frame(-f0, ax, ay, az, VIR, p, 0, PACK)
    _per_frame(-f1, ax, ay, az, VIR, p, 1, PACK)
    _per_frame(-f2, ax, ay, az, VIR, p, 2, PACK)
    return (tl.gather(f0, inv, axis=0), tl.gather(f1, inv, axis=0), tl.gather(f2, inv, axis=0))


@libentry(cache_binding=True)
@triton.jit
def tile_force_virial(
    V,
    ORDER,
    DU,
    DX,
    DW,
    Y,
    VIR,
    B,
    SLOPE,
    BASE,
    SIZE,
    RC: tl.constexpr,
    EPS: tl.constexpr,
    N: tl.constexpr,
    T: tl.constexpr,
    PACK: tl.constexpr,
    CROSS: tl.constexpr,
):
    for idx in range(tl.program_id(0), SIZE, tl.num_programs(0)):
        b = BASE + idx
        if PACK < 32:
            gx, gy, gz = _packed_vjp(
                V, ORDER, DU, DX, DW, B * N * N, RC, EPS, b, T, BASE * T, SLOPE, VIR, PACK
            )
        else:
            gx, gy, gz = _vjp(V, ORDER, DU, DX, DW, B * N * N, RC, EPS, b, T, BASE * T, SLOPE, VIR)
        if CROSS:
            # Destination and source contributions live on different tiles.
            # Each block writes one row vector and its peer's column vector.
            x = tl.reshape(gx, (N, N))
            y = tl.reshape(gy, (N, N))
            z = tl.reshape(gz, (N, N))
            f = _pack3(tl.sum(x, 1), tl.sum(y, 1), tl.sum(z, 1), N)
            g = _pack3(tl.sum(x, 0), tl.sum(y, 0), tl.sum(z, 0), N)
            tl.store(
                Y + (B + (b ^ 1)) * (N * 3) + tl.arange(0, N * 3), tl.reshape(tl.trans(g), (N * 3,))
            )
        else:
            f = _pack3(_force(gx, N), _force(gy, N), _force(gz, N), N)
        tl.store(Y + b * (N * 3) + tl.arange(0, N * 3), tl.reshape(tl.trans(f), (N * 3,)))


@triton.jit
def _small_force(g, p, PACK: tl.constexpr):
    matrix = tl.reshape(g, (PACK, 32))
    ids = (p % (32 // PACK)) * PACK + tl.arange(0, PACK)
    own = tl.sum(matrix, 1)
    incoming = tl.gather(tl.sum(matrix, 0), ids, axis=0)
    return own - incoming


@libentry(cache_binding=True)
@triton.jit
def small_force_virial(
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
    RC: tl.constexpr,
    EPS: tl.constexpr,
    PACK: tl.constexpr,
):
    # One physical frame per program iteration, even when rows are packed for the projection.
    for idx in range(tl.program_id(0), SIZE // PACK, tl.num_programs(0)):
        b = BASE // PACK + idx
        gx, gy, gz = _vjp(
            V, ORDER, DU, DX, DW, M * 32, RC, EPS, b, PACK * 32, BASE * 32, SLOPE, VIR
        )
        f = _pack3(
            _small_force(gx, b, PACK), _small_force(gy, b, PACK), _small_force(gz, b, PACK), PACK
        )
        tl.store(Y + b * (PACK * 3) + tl.arange(0, PACK * 3), tl.reshape(tl.trans(f), (PACK * 3,)))
