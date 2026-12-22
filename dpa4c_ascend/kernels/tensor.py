"""Symmetric traceless tensors, invariant contractions and their adjoints."""

import torch
import triton
import triton.language as tl
from flag_gems.utils import libentry

from .common import cores, opt


@libentry(cache_binding=True)
@triton.jit
def dpfx_traceless(
    X,
    Y,
    LOOK,
    SCALE,
    M,
    R: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
):
    for p in range(tl.program_id(0), M // R, tl.num_programs(0)):
        x = tl.load(X + p * R * C + tl.arange(0, R * C))
        v = tl.arange(0, R * D)
        z = tl.full((R * D,), 0.0, tl.float32)
        for j in tl.static_range(K):
            ix = tl.load(LOOK + j * R * D + v)
            sc = tl.load(SCALE + j * R * D + v)
            z += tl.gather(x, ix, axis=0) * sc
        tl.store(Y + p * R * D + v, z)


def maps(rank, device, rows):
    m = torch.zeros(rank, 9, 5, rank, dtype=torch.float64)
    a, b = 2**-0.5, 6**-0.5
    for k in range(rank):
        for i, j in [(1, 0), (3, 0), (2, 3), (6, 3), (5, 1), (7, 1)]:
            m[k, i, j, k] = a
        m[k, 0, 2, k] = m[k, 4, 2, k] = -b
        m[k, 0, 4, k] = a
        m[k, 4, 4, k] = -a
        m[k, 8, 2, k] = 2 * b

    def build(mat):
        d, c = mat.shape
        k = int((mat != 0).sum(1).max())
        ix = mat.abs().topk(k, dim=1).indices
        s = mat.gather(1, ix)
        idx = (ix.T[:, None, :] + torch.arange(rows)[None, :, None] * c).contiguous().int()
        return (
            idx.to(device),
            s.T[:, None, :].expand(-1, rows, -1).contiguous().float().to(device),
            rows,
            c,
            d,
            k,
        )

    mat = m.view(rank * 9, 5 * rank)
    return build(mat), build(mat.T)


def apply_map(x, config, shape):
    idx, sc, r, c, d, k = config
    n = len(x)
    assert n % r == 0 and x.numel() == n * c and x.dtype == torch.float32
    y = x.new_empty(n, *shape)
    dpfx_traceless[(cores,)](x.contiguous(), y, idx, sc, n, r, c, d, k, **opt)
    return y


class STF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, lookup):
        ctx.lookup = lookup[1]
        return apply_map(p, lookup[0], (p.size(-1), 3, 3))

    @staticmethod
    def backward(ctx, g):
        return apply_map(g, ctx.lookup, (5, g.size(1))), None


@libentry(cache_binding=True)
@triton.jit
def dpfx_mix(X, P, S, Y, M, H: tl.constexpr, R: tl.constexpr):
    for p in range(tl.program_id(0), M // R * H, tl.num_programs(0)):
        j = p % H
        i = tl.load(P + j)
        s = tl.load(S + j)
        u = p // H * R + tl.arange(0, R)
        tl.store(Y + j * M + u, tl.load(X + i * M + u) * s)


def weighted(x, idx, w):
    m, h = x.shape
    assert x.dtype == torch.float32 and m % 1024 == 0 and idx.numel() == w.numel() == h
    y = x.new_empty(h, m)
    dpfx_mix[(cores,)](x.T.contiguous(), idx, w, y, m, h, 1024, **opt)
    return y.T


class Mix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, pair):
        ctx.inv = pair[1]
        return weighted(x, *pair[0])

    @staticmethod
    def backward(ctx, g):
        return weighted(g, *ctx.inv), None


@libentry(cache_binding=True)
@triton.jit
def dpfx_trace(A, G, OUT, M, REV: tl.constexpr, T: tl.constexpr):
    for p in range(tl.program_id(0), tl.cdiv(M, T), tl.num_programs(0)):
        u = p * T + tl.arange(0, T)
        ok = u < M
        # begin
        a00 = tl.load(A + 0 * M + u, ok, other=0.0)
        a01 = tl.load(A + 1 * M + u, ok, other=0.0)
        a02 = tl.load(A + 2 * M + u, ok, other=0.0)
        a10 = tl.load(A + 3 * M + u, ok, other=0.0)
        a11 = tl.load(A + 4 * M + u, ok, other=0.0)
        a12 = tl.load(A + 5 * M + u, ok, other=0.0)
        a20 = tl.load(A + 6 * M + u, ok, other=0.0)
        a21 = tl.load(A + 7 * M + u, ok, other=0.0)
        a22 = tl.load(A + 8 * M + u, ok, other=0.0)
        b00 = tl.load(A + 9 * M + u, ok, other=0.0)
        b01 = tl.load(A + 10 * M + u, ok, other=0.0)
        b02 = tl.load(A + 11 * M + u, ok, other=0.0)
        b10 = tl.load(A + 12 * M + u, ok, other=0.0)
        b11 = tl.load(A + 13 * M + u, ok, other=0.0)
        b12 = tl.load(A + 14 * M + u, ok, other=0.0)
        b20 = tl.load(A + 15 * M + u, ok, other=0.0)
        b21 = tl.load(A + 16 * M + u, ok, other=0.0)
        b22 = tl.load(A + 17 * M + u, ok, other=0.0)
        asq00 = a00 * a00 + a01 * a10 + a02 * a20
        asq01 = a00 * a01 + a01 * a11 + a02 * a21
        asq02 = a00 * a02 + a01 * a12 + a02 * a22
        asq11 = a10 * a01 + a11 * a11 + a12 * a21
        asq12 = a10 * a02 + a11 * a12 + a12 * a22
        asq22 = a20 * a02 + a21 * a12 + a22 * a22
        bsq00 = b00 * b00 + b01 * b10 + b02 * b20
        bsq01 = b00 * b01 + b01 * b11 + b02 * b21
        bsq02 = b00 * b02 + b01 * b12 + b02 * b22
        bsq11 = b10 * b01 + b11 * b11 + b12 * b21
        bsq12 = b10 * b02 + b11 * b12 + b12 * b22
        bsq22 = b20 * b02 + b21 * b12 + b22 * b22
        if REV:
            g0 = tl.load(G + 0 * M + u, ok, other=0.0)
            g1 = tl.load(G + 1 * M + u, ok, other=0.0)
            g2 = tl.load(G + 2 * M + u, ok, other=0.0)
            g3 = tl.load(G + 3 * M + u, ok, other=0.0)
            ab = (a00 * b00 + a01 * b10 + a02 * b20) + (b00 * a00 + b01 * a10 + b02 * a20)
            da = 3.0 * g0 * asq00 + g1 * ab + g2 * bsq00
            db = 3.0 * g3 * bsq00 + g2 * ab + g1 * asq00
            tl.store(OUT + 0 * M + u, da, ok)
            tl.store(OUT + 9 * M + u, db, ok)
            ab = (a00 * b01 + a01 * b11 + a02 * b21) + (b00 * a01 + b01 * a11 + b02 * a21)
            da = 3.0 * g0 * asq01 + g1 * ab + g2 * bsq01
            db = 3.0 * g3 * bsq01 + g2 * ab + g1 * asq01
            tl.store(OUT + 1 * M + u, da, ok)
            tl.store(OUT + 10 * M + u, db, ok)
            tl.store(OUT + 3 * M + u, da, ok)
            tl.store(OUT + 12 * M + u, db, ok)
            ab = (a00 * b02 + a01 * b12 + a02 * b22) + (b00 * a02 + b01 * a12 + b02 * a22)
            da = 3.0 * g0 * asq02 + g1 * ab + g2 * bsq02
            db = 3.0 * g3 * bsq02 + g2 * ab + g1 * asq02
            tl.store(OUT + 2 * M + u, da, ok)
            tl.store(OUT + 11 * M + u, db, ok)
            tl.store(OUT + 6 * M + u, da, ok)
            tl.store(OUT + 15 * M + u, db, ok)
            ab = (a10 * b01 + a11 * b11 + a12 * b21) + (b10 * a01 + b11 * a11 + b12 * a21)
            da = 3.0 * g0 * asq11 + g1 * ab + g2 * bsq11
            db = 3.0 * g3 * bsq11 + g2 * ab + g1 * asq11
            tl.store(OUT + 4 * M + u, da, ok)
            tl.store(OUT + 13 * M + u, db, ok)
            ab = (a10 * b02 + a11 * b12 + a12 * b22) + (b10 * a02 + b11 * a12 + b12 * a22)
            da = 3.0 * g0 * asq12 + g1 * ab + g2 * bsq12
            db = 3.0 * g3 * bsq12 + g2 * ab + g1 * asq12
            tl.store(OUT + 5 * M + u, da, ok)
            tl.store(OUT + 14 * M + u, db, ok)
            tl.store(OUT + 7 * M + u, da, ok)
            tl.store(OUT + 16 * M + u, db, ok)
            ab = (a20 * b02 + a21 * b12 + a22 * b22) + (b20 * a02 + b21 * a12 + b22 * a22)
            da = 3.0 * g0 * asq22 + g1 * ab + g2 * bsq22
            db = 3.0 * g3 * bsq22 + g2 * ab + g1 * asq22
            tl.store(OUT + 8 * M + u, da, ok)
            tl.store(OUT + 17 * M + u, db, ok)
        else:
            tl.store(
                OUT + 0 * M + u,
                asq00 * a00
                + asq01 * a01
                + asq02 * a02
                + asq01 * a10
                + asq11 * a11
                + asq12 * a12
                + asq02 * a20
                + asq12 * a21
                + asq22 * a22,
                ok,
            )
            tl.store(
                OUT + 1 * M + u,
                asq00 * b00
                + asq01 * b01
                + asq02 * b02
                + asq01 * b10
                + asq11 * b11
                + asq12 * b12
                + asq02 * b20
                + asq12 * b21
                + asq22 * b22,
                ok,
            )
            tl.store(
                OUT + 2 * M + u,
                bsq00 * a00
                + bsq01 * a01
                + bsq02 * a02
                + bsq01 * a10
                + bsq11 * a11
                + bsq12 * a12
                + bsq02 * a20
                + bsq12 * a21
                + bsq22 * a22,
                ok,
            )
            tl.store(
                OUT + 3 * M + u,
                bsq00 * b00
                + bsq01 * b01
                + bsq02 * b02
                + bsq01 * b10
                + bsq11 * b11
                + bsq12 * b12
                + bsq02 * b20
                + bsq12 * b21
                + bsq22 * b22,
                ok,
            )


class Trace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t):
        n = t.shape[0]
        assert t.shape == (n, 2, 3, 3) and t.dtype == torch.float32
        a = t.flatten(1).T.contiguous()
        ctx.save_for_backward(a)
        o = t.new_empty((4, n))
        dpfx_trace[(min(cores, triton.cdiv(n, 256)),)](a, a, o, n, False, 256, **opt)
        return o.T

    @staticmethod
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        n = a.shape[-1]
        o = torch.empty_like(a)
        dpfx_trace[(min(cores, triton.cdiv(n, 256)),)](a, g.T.contiguous(), o, n, True, 256, **opt)
        return o.T.reshape(n, 2, 3, 3)


@libentry(cache_binding=True)
@triton.jit
def dpfx_norm_squared(
    X, Y, G, M, H: tl.constexpr, D: tl.constexpr, R: tl.constexpr, REV: tl.constexpr
):
    for p in range(tl.program_id(0), M // R * H, tl.num_programs(0)):
        c = p % H
        u = p // H * R + tl.arange(0, R)
        if REV:
            grad = tl.load(G + c * M + u) * 2.0
            for j in tl.static_range(D):
                off = (c * D + j) * M + u
                tl.store(Y + off, tl.load(X + off) * grad)
        else:
            s = tl.full((R,), 0.0, tl.float32)
            for j in tl.static_range(D):
                val = tl.load(X + (c * D + j) * M + u)
                s += val * val
            tl.store(Y + c * M + u, s)


class Norm4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tv):
        n, p, k, d = tv.shape
        assert n % 1024 == 0 and tv.dtype == torch.float32 and 1 <= d <= 8
        x = tv.movedim(0, -1).contiguous()
        ctx.save_for_backward(x)
        ctx.meta = n, p * k, d, 1024
        y = tv.new_empty(p * k, n)
        dpfx_norm_squared[(cores,)](x, y, y, *ctx.meta, False, **opt)
        return y.T

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        y = torch.empty_like(x)
        dpfx_norm_squared[(cores,)](x, y, g.T.contiguous(), *ctx.meta, True, **opt)
        return y.movedim(-1, 0)


@libentry(cache_binding=True)
@triton.jit
def dpfx_contract(
    A,
    B,
    OUT,
    N,
    M: tl.constexpr,
    K: tl.constexpr,
    J: tl.constexpr,
    OUTER: tl.constexpr,
    MODE: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
):
    # M=P*I rows, K probes, J contraction dimensions. Atom is the unit-stride index.
    for block in range(tl.program_id(0), tl.cdiv(N, T) * D, tl.num_programs(0)):
        c = block % D
        u = block // D * T + tl.arange(0, T)
        acc = tl.full((T,), 0.0, tl.float32)
        if MODE == 0:
            r = c // (K * OUTER) * OUTER + c % OUTER
            v = c // OUTER % K
            for q in tl.static_range(J):
                acc += tl.load(A + (r * J + q) * N + u) * tl.load(B + (v * J + q) * N + u)
        elif MODE == 1:
            r = c // J
            j = c % J
            for q in tl.static_range(K):
                acc += tl.load(A + ((r // OUTER * K + q) * OUTER + r % OUTER) * N + u) * tl.load(
                    B + (q * J + j) * N + u
                )
        else:
            v = c // J
            j = c % J
            for q in tl.static_range(M):
                acc += tl.load(A + ((q // OUTER * K + v) * OUTER + q % OUTER) * N + u) * tl.load(
                    B + (q * J + j) * N + u
                )
        tl.store(OUT + c * N + u, acc)


def contract(a, b, layout, mode):
    n, p, i, j, k = layout
    shape = [(p, k, i), (p, i, j), (k, j)][mode]
    o = a.new_empty(*shape, n)
    dpfx_contract[(cores,)](a, b, o, n, p * i, k, j, i, mode, o.numel() // n, 2048, **opt)
    return o.movedim(-1, 0)


class Shared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        n, p, i, j = a.shape
        k = b.shape[1]
        assert (
            a.dtype == b.dtype == torch.float32 and b.shape == (n, k, j) and max(j, k, p * i) <= 16
        )
        a, b = a.movedim(0, -1).contiguous(), b.movedim(0, -1).contiguous()
        ctx.save_for_backward(a, b)
        ctx.layout = n, p, i, j, k
        return contract(a, b, ctx.layout, 0)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        gt = g.movedim(0, -1).contiguous()
        return contract(gt, b, ctx.layout, 1), contract(gt, a, ctx.layout, 2)
