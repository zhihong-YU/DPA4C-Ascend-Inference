"""Upper triangles of Gram matrices and the rank 1,1,2 bispectrum."""

import triton
import triton.language as tl
from flag_gems.utils import libentry


@libentry(cache_binding=True)
@triton.jit
def dpfx_gram_upper(
    X, MAP, Y, N, W: tl.constexpr, D: tl.constexpr, P: tl.constexpr, T: tl.constexpr
):
    for block in range(tl.program_id(0), tl.cdiv(N, T) * P, tl.num_programs(0)):
        c = block % P
        u = block // P * T + tl.arange(0, T)
        ix = tl.load(MAP + c)
        a = ix // W
        b = ix % W
        scale = tl.where(a == b, 1.0, 1.4142135623730951)
        acc = tl.full((T,), 0.0, tl.float32)
        for d in tl.static_range(D):
            acc += tl.load(X + (a * D + d) * N + u) * tl.load(X + (b * D + d) * N + u)
        tl.store(Y + c * N + u, acc * scale)


@libentry(cache_binding=True)
@triton.jit
def dpfx_gram_l1_grad(X, G, OUT, N, W: tl.constexpr, R: tl.constexpr):
    for block in range(tl.program_id(0), N // R * (W // 2), tl.num_programs(0)):
        a = block % (W // 2) * 2
        i = block // (W // 2) * R + tl.arange(0, R)
        out0_0 = tl.full((R,), 0.0, tl.float32)
        out0_1 = tl.full((R,), 0.0, tl.float32)
        out0_2 = tl.full((R,), 0.0, tl.float32)
        out1_0 = tl.full((R,), 0.0, tl.float32)
        out1_1 = tl.full((R,), 0.0, tl.float32)
        out1_2 = tl.full((R,), 0.0, tl.float32)
        for b in tl.static_range(W):
            x0 = tl.load(X + (b * 3 + 0) * N + i)
            x1 = tl.load(X + (b * 3 + 1) * N + i)
            x2 = tl.load(X + (b * 3 + 2) * N + i)
            c = a + 0
            mn = tl.minimum(c, b)
            mx = tl.maximum(c, b)
            ind = mn * W - mn * (mn + 1) // 2 + mx
            g = tl.load(G + ind * N + i) * tl.where(c == b, 2.0, 1.4142135623730951)
            out0_0 += g * x0
            out0_1 += g * x1
            out0_2 += g * x2
            c = a + 1
            mn = tl.minimum(c, b)
            mx = tl.maximum(c, b)
            ind = mn * W - mn * (mn + 1) // 2 + mx
            g = tl.load(G + ind * N + i) * tl.where(c == b, 2.0, 1.4142135623730951)
            out1_0 += g * x0
            out1_1 += g * x1
            out1_2 += g * x2
        tl.store(OUT + ((a + 0) * 3 + 0) * N + i, out0_0)
        tl.store(OUT + ((a + 0) * 3 + 1) * N + i, out0_1)
        tl.store(OUT + ((a + 0) * 3 + 2) * N + i, out0_2)
        tl.store(OUT + ((a + 1) * 3 + 0) * N + i, out1_0)
        tl.store(OUT + ((a + 1) * 3 + 1) * N + i, out1_1)
        tl.store(OUT + ((a + 1) * 3 + 2) * N + i, out1_2)


@libentry(cache_binding=True)
@triton.jit
def dpfx_gram_l2_grad(X, G, OUT, N, W: tl.constexpr, R: tl.constexpr):
    for block in range(tl.program_id(0), N // R * (W // 1), tl.num_programs(0)):
        a = block % (W // 1) * 1
        i = block // (W // 1) * R + tl.arange(0, R)
        out0_0 = tl.full((R,), 0.0, tl.float32)
        out0_1 = tl.full((R,), 0.0, tl.float32)
        out0_2 = tl.full((R,), 0.0, tl.float32)
        out0_3 = tl.full((R,), 0.0, tl.float32)
        out0_4 = tl.full((R,), 0.0, tl.float32)
        for b in tl.static_range(W):
            x0 = tl.load(X + (b * 5 + 0) * N + i)
            x1 = tl.load(X + (b * 5 + 1) * N + i)
            x2 = tl.load(X + (b * 5 + 2) * N + i)
            x3 = tl.load(X + (b * 5 + 3) * N + i)
            x4 = tl.load(X + (b * 5 + 4) * N + i)
            c = a + 0
            mn = tl.minimum(c, b)
            mx = tl.maximum(c, b)
            ind = mn * W - mn * (mn + 1) // 2 + mx
            g = tl.load(G + ind * N + i) * tl.where(c == b, 2.0, 1.4142135623730951)
            out0_0 += g * x0
            out0_1 += g * x1
            out0_2 += g * x2
            out0_3 += g * x3
            out0_4 += g * x4
        tl.store(OUT + ((a + 0) * 5 + 0) * N + i, out0_0)
        tl.store(OUT + ((a + 0) * 5 + 1) * N + i, out0_1)
        tl.store(OUT + ((a + 0) * 5 + 2) * N + i, out0_2)
        tl.store(OUT + ((a + 0) * 5 + 3) * N + i, out0_3)
        tl.store(OUT + ((a + 0) * 5 + 4) * N + i, out0_4)


@libentry(cache_binding=True)
@triton.jit
def dpfx_gram_l3(X, MAP, Y, N, W: tl.constexpr, D: tl.constexpr, P: tl.constexpr, T: tl.constexpr):
    for block in range(tl.program_id(0), tl.cdiv(N, T) * P, tl.num_programs(0)):
        c = block % P
        u = block // P * T + tl.arange(0, T)
        ix = tl.load(MAP + c)
        a = ix // W
        b = ix % W
        scale = tl.where(a == b, 1.0, 1.4142135623730951)
        acc = tl.full((T,), 0.0, tl.float32)
        for d in tl.static_range(D):
            acc += tl.load(X + (d * W + a) * N + u) * tl.load(X + (d * W + b) * N + u)
        tl.store(Y + c * N + u, acc * scale)


@libentry(cache_binding=True)
@triton.jit
def dpfx_gram_l3_grad(X, G, OUT, N, W: tl.constexpr, R: tl.constexpr):
    for block in range(tl.program_id(0), N // R * (W // 1), tl.num_programs(0)):
        a = block % (W // 1) * 1
        i = block // (W // 1) * R + tl.arange(0, R)
        out0_0 = tl.full((R,), 0.0, tl.float32)
        out0_1 = tl.full((R,), 0.0, tl.float32)
        out0_2 = tl.full((R,), 0.0, tl.float32)
        out0_3 = tl.full((R,), 0.0, tl.float32)
        out0_4 = tl.full((R,), 0.0, tl.float32)
        out0_5 = tl.full((R,), 0.0, tl.float32)
        out0_6 = tl.full((R,), 0.0, tl.float32)
        for b in tl.static_range(W):
            x0 = tl.load(X + (0 * W + b) * N + i)
            x1 = tl.load(X + (1 * W + b) * N + i)
            x2 = tl.load(X + (2 * W + b) * N + i)
            x3 = tl.load(X + (3 * W + b) * N + i)
            x4 = tl.load(X + (4 * W + b) * N + i)
            x5 = tl.load(X + (5 * W + b) * N + i)
            x6 = tl.load(X + (6 * W + b) * N + i)
            c = a + 0
            mn = tl.minimum(c, b)
            mx = tl.maximum(c, b)
            ind = mn * W - mn * (mn + 1) // 2 + mx
            g = tl.load(G + ind * N + i) * tl.where(c == b, 2.0, 1.4142135623730951)
            out0_0 += g * x0
            out0_1 += g * x1
            out0_2 += g * x2
            out0_3 += g * x3
            out0_4 += g * x4
            out0_5 += g * x5
            out0_6 += g * x6
        tl.store(OUT + (a + 0 + 0 * W) * N + i, out0_0)
        tl.store(OUT + (a + 0 + 1 * W) * N + i, out0_1)
        tl.store(OUT + (a + 0 + 2 * W) * N + i, out0_2)
        tl.store(OUT + (a + 0 + 3 * W) * N + i, out0_3)
        tl.store(OUT + (a + 0 + 4 * W) * N + i, out0_4)
        tl.store(OUT + (a + 0 + 5 * W) * N + i, out0_5)
        tl.store(OUT + (a + 0 + 6 * W) * N + i, out0_6)


@libentry(cache_binding=True)
@triton.jit
def dpfx_bispectrum_grad(
    G,
    X,
    OUT,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    LEFT: tl.constexpr,
    REV: tl.constexpr,
):
    for p in range(tl.program_id(0), M // R * (N if LEFT else K * N), tl.num_programs(0)):
        c = p % (N if LEFT else K * N)
        u = p // (N if LEFT else K * N) * R + tl.arange(0, R)
        col = c % N
        a = tl.full((R,), 0.0, tl.float32)
        b = tl.full((R,), 0.0, tl.float32)
        d = tl.full((R,), 0.0, tl.float32)
        if LEFT:
            for s in range(col, N):
                j = N - 1 + col - s if REV else s
                for r in tl.static_range(K):
                    k = K - 1 - r if REV else r
                    t = (col * N - col * (col + 1) // 2 + j) * K + k
                    g = tl.load(G + t * M + u)
                    ix = (k * N + j) * 3
                    a += g * tl.load(X + ix * M + u)
                    b += g * tl.load(X + (ix + 1) * M + u)
                    d += g * tl.load(X + (ix + 2) * M + u)
        else:
            for s in range(0, col + 1):
                i = col - s if REV else s
                t = (i * N - i * (i + 1) // 2 + col) * K + c // N
                g = tl.load(G + t * M + u)
                a += g * tl.load(X + i * 3 * M + u)
                b += g * tl.load(X + (i * 3 + 1) * M + u)
                d += g * tl.load(X + (i * 3 + 2) * M + u)
        tl.store(OUT + c * 3 * M + u, a)
        tl.store(OUT + (c * 3 + 1) * M + u, b)
        tl.store(OUT + (c * 3 + 2) * M + u, d)
