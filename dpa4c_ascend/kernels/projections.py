"""Small Gaunt and degree-two projections with precision-aware operands."""

import torch
import triton
import triton.language as tl
from flag_gems.utils import libentry

from .common import cores, opt


@triton.jit
def _hf32(x):
    return ((x.to(tl.int32, bitcast=True) + 2048) & (-4096)).to(tl.float32, bitcast=True)


@libentry(cache_binding=True)
@triton.jit
def dpfx_project_grad_hf(
    G, W, OUT, M, H: tl.constexpr, BLOCK: tl.constexpr, ONLY: tl.constexpr, ROUND: tl.constexpr
):
    for p in range(tl.program_id(0), M // BLOCK, tl.num_programs(0)):
        u = p * BLOCK + tl.arange(0, BLOCK)
        a = tl.load(G + u)
        b = tl.load(G + M + u)
        if ROUND:
            a = _hf32(a)
            b = _hf32(b)
        if ONLY:
            tl.store(OUT + u, a)
            tl.store(OUT + M + u, b)
        else:
            j = tl.arange(0, H)
            la = tl.load(W + j * 2)
            lb = tl.load(W + j * 2 + 1)
            value = la[:, None] * a[None, :] + lb[:, None] * b[None, :]
            tl.store(OUT + j[:, None] * M + u[None, :], value)


@libentry(cache_binding=True)
@triton.jit
def dpfx_project_grad_fp(G, W, Y, M, R: tl.constexpr):
    i = tl.arange(0, 16)
    j = tl.arange(0, 16)
    w = tl.load(W + i[:, None] * 2 + j[None, :], (i[:, None] < 8) & (j[None, :] < 2), other=0.0)
    for p in range(tl.program_id(0), M // R, tl.num_programs(0)):
        u = p * R + tl.arange(0, R)
        x = tl.load(G + j[:, None] * M + u[None, :], j[:, None] < 2, other=0.0)
        y = tl.dot(w, x, allow_tf32=False)
        tl.store(Y + i[:, None] * M + u[None, :], y, i[:, None] < 8)


@libentry(cache_binding=True)
@triton.jit
def dpfx_gaunt_project(W, X, Y, M, H: tl.constexpr, K: tl.constexpr, R: tl.constexpr):
    for p in range(tl.program_id(0), M // R * H, tl.num_programs(0)):
        i = p % H
        u = p // H * R + tl.arange(0, R)
        acc = tl.full((R,), 0.0, tl.float32)
        for k in tl.static_range(K):
            acc += tl.load(W + i * K + k) * tl.load(X + k * M + u)
        tl.store(Y + i * M + u, acc)


def small(w, x, tile):
    h, k = w.shape
    m = x.shape[1]
    assert x.shape[0] == k and x.dtype == w.dtype == torch.float32 and m % tile == 0
    y = x.new_empty(h, m)
    dpfx_gaunt_project[(cores,)](w.contiguous(), x.contiguous(), y, m, h, k, tile, **opt)
    return y


@libentry(cache_binding=True)
@triton.jit
def dpfx_round_even(X, Y, M, B: tl.constexpr, SHIFT: tl.constexpr):
    for p in range(tl.program_id(0), tl.cdiv(M, B), tl.num_programs(0)):
        u = p * B + tl.arange(0, B)
        s = tl.load(X + u, u < M, other=0)
        v = (s + ((1 << (SHIFT - 1)) - 1) + ((s >> SHIFT) & 1)) & (-(1 << SHIFT))
        tl.store(Y + u, v, u < M)


def quant(x, shift):
    x = x.contiguous()
    y = torch.empty_like(x)
    dpfx_round_even[(min(cores, (x.numel() + 2047) // 2048),)](
        x.view(torch.int32), y.view(torch.int32), x.numel(), 2048, shift, **opt
    )
    return y
