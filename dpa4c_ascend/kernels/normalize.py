"""Pack normalized scalar and angular moments and assemble the angular adjoints."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from flag_gems.utils import libentry


@libentry(cache_binding=True)
@triton.jit
def dpfx_normalize(
    W, S, A, OA, OB, OF, SVAL, AVAL, TAB, M, PACK, R: tl.constexpr, FLOOR: tl.constexpr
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
        w = tl.load(W + e)
        m = w * w
        sn = tl.sqrt(tl.sum(m, 1) + FLOOR)
        an = tl.sqrt(tl.sum(m * m, 1) + FLOOR)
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


@libentry(cache_binding=True)
@triton.jit
def dpfx_norm_grad(
    W,
    S,
    A,
    OS,
    OA,
    OB,
    OF,
    SVAL,
    AVAL,
    DS,
    DA,
    DB,
    DF,
    GSVAL,
    GAVAL,
    DW,
    LUT,
    M,
    STR,
    R: tl.constexpr,
    FLOOR: tl.constexpr,
):
    u = tl.arange(0, R * 256)
    index = tl.load(LUT + u)
    for p in range(tl.program_id(0), M // R, tl.num_programs(0)):
        i = p * R + tl.arange(0, R)
        e = i[:, None] * 32 + tl.arange(0, 32)[None, :]
        w = tl.load(W + e)
        m = w * w
        sn = tl.load(SVAL + i)
        an = tl.load(AVAL + i)
        sc = 1.0 / sn
        ac = 1.0 / an
        s = i[:, None] * 128 + tl.arange(0, 128)[None, :]
        b = i[:, None] * 40 + tl.arange(0, 40)[None, :]
        col = tl.arange(0, 128)[:, None] * STR + i[None, :]
        gs = tl.trans(tl.load(DS + col))
        ia = tl.arange(0, 48)[:, None] * STR + i[None, :]
        ga = tl.trans(tl.load(DA + ia))
        va = tl.trans(tl.load(OA + ia))
        gb = tl.load(DB + b)
        vb = tl.load(OB + b)
        ip = tl.arange(0, 7)[:, None] * STR + i[None, :]
        gf = tl.trans(tl.load(DF + ip))
        fv = tl.trans(tl.load(OF + ip))
        sx = tl.trans(tl.load(OS + col))
        ds = tl.sum(gs * sx, 1)
        da = tl.sum(ga * va, 1) + tl.sum(gb * vb, 1) + tl.sum(gf * fv, 1)
        tl.store(S + s, gs * sc[:, None])
        packed = tl.full((R * 96,), 0.0, tl.float32)
        packed = tle.dsa.insert_slice(
            packed, tl.reshape(ga * ac[:, None], (R * 48,)), (0,), (R * 48,), (1,)
        )
        packed = tle.dsa.insert_slice(
            packed, tl.reshape(gb * ac[:, None], (R * 40,)), (R * 48,), (R * 40,), (1,)
        )
        packed = tle.dsa.insert_slice(
            packed, tl.reshape(gf * ac[:, None], (R * 7,)), (R * 88,), (R * 7,), (1,)
        )
        tl.store(A + p * (R * 256) + u, tl.gather(packed, index, axis=0))
        tl.store(
            DW + e,
            ((tl.load(GSVAL + i) - ds * sc) * sc)[:, None] * w
            + (2.0 * (tl.load(GAVAL + i) - da * ac) * ac)[:, None] * w * m,
        )
