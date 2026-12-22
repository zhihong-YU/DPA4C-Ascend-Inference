"""Pack normalized scalar and angular moments and assemble the angular adjoints."""

import triton
import triton.experimental.tle.language as tle  # noqa: F401
import triton.language as tl
from flag_gems.utils import libentry


@libentry(cache_binding=True)
@triton.jit
def tile_normalize(
    W,
    S,
    A,
    OA,
    OB,
    OF,
    SVAL,
    AVAL,
    TAB,
    M,
    PACK,
    PASSES: tl.constexpr,
    R: tl.constexpr,
    FLOOR: tl.constexpr,
):
    u1 = tl.arange(0, R * 48)
    u2 = tl.arange(0, R * 40)
    u3 = tl.arange(0, R * 7)
    ia = tl.load(TAB + u1)
    ib = tl.load(TAB + 32 * 48 + u2)
    ic = tl.load(TAB + 32 * 88 + u3)
    for p in range(tl.program_id(0), M // R, tl.num_programs(0)):
        i = p * R + tl.arange(0, R)
        e = i[:, None] * 32 + tl.arange(0, 32)[None, :]
        s = i[:, None] * 128 + tl.arange(0, 128)[None, :]
        sw = tl.full((R,), 0.0, tl.float32)
        aw = tl.full((R,), 0.0, tl.float32)
        for k in range(PASSES):
            w = tl.load(W + k * M * 32 + e)
            m = w * w
            sw += tl.sum(m, 1)
            aw += tl.sum(m * m, 1)
        sn = tl.sqrt(sw + FLOOR)
        an = tl.sqrt(aw + FLOOR)
        tl.store(SVAL + i, sn)
        tl.store(AVAL + i, an)
        sc = 1.0 / sn
        ac = 1.0 / an
        val = tl.load(S + s) * sc[:, None]
        lo = tl.arange(0, 128)[:, None] * M + i[None, :]
        tl.store(PACK + lo, tl.trans(val))
        data = tl.load(A + p * (R * 256) + tl.arange(0, R * 256))
        xa = tl.gather(data, ia, axis=0)
        xb = tl.gather(data, ib, axis=0)
        xf = tl.gather(data, ic, axis=0)
        b = i[:, None] * 40 + tl.arange(0, 40)[None, :]
        tl.store(
            OA + tl.arange(0, 48)[:, None] * M + i[None, :], tl.reshape(xa, (48, R)) * ac[None, :]
        )
        tl.store(OB + b, tl.reshape(xb, (R, 40)) * ac[:, None])
        off = tl.arange(0, 7)[:, None] * M + i[None, :]
        tl.store(OF + off, tl.reshape(xf, (7, R)) * ac[None, :])
