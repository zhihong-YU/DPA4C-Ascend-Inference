"""Cube tiles take pre-rounded inputs in HF32 mode. Triangular products use vector cores."""

import torch
import triton
import triton.language as tl
from flag_gems.utils import libentry

from .common import cores, opt


@libentry(cache_binding=True)
@triton.jit
def dpfx_mm(
    A,
    B,
    C,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TA: tl.constexpr,
    TB: tl.constexpr,
    ORIENT: tl.constexpr,
):
    for p in range(tl.program_id(0), M // BM * (N // BN), tl.num_programs(0)):
        if ORIENT:
            m = p % (M // BM) * BM + tl.arange(0, BM)
            n = p // (M // BM) * BN + tl.arange(0, BN)
        else:
            m = p // (N // BN) * BM + tl.arange(0, BM)
            n = p % (N // BN) * BN + tl.arange(0, BN)
        acc = tl.full((BM, BN), 0.0, tl.float32)
        for it in range(K // BK):
            k = it * BK + tl.arange(0, BK)
            if TA:
                a = tl.trans(tl.load(A + k[:, None] * M + m[None, :]))
            else:
                a = tl.load(A + m[:, None] * K + k[None, :])
            if TB:
                b = tl.trans(tl.load(B + n[:, None] * K + k[None, :]))
            else:
                b = tl.load(B + k[:, None] * N + n[None, :])
            acc = tl.dot(a, b, acc, input_precision="ieee")
        tl.store(C + m[:, None] * N + n[None, :], acc)


def cube(x, y, out, tile):
    m, k = x.shape
    n = y.size(1)
    bm, bn, bk = tile
    if not (
        m % bm == n % bn == k % bk == 0
        and x.is_contiguous()
        and out.is_contiguous()
        and (y.is_contiguous() or y.T.is_contiguous())
        and out.shape == (m, n)
        and all(t.dtype == torch.float32 and t.device == x.device for t in (x, y, out))
    ):
        return None
    dpfx_mm[(min(24, (m // bm) * (n // bn)),)](
        x,
        y,
        out,
        m,
        n,
        k,
        bm,
        bn,
        bk,
        False,
        not y.is_contiguous(),
        0,
        num_stages=2,
        enable_fp_fusion=False,
    )
    return out


@libentry(cache_binding=True)
@triton.jit
def dpfx_bispectrum_pair(A, B, Y, S, M, T: tl.constexpr):
    for q in range(tl.program_id(0), M // T, tl.num_programs(0)):
        i = q * T + tl.arange(0, T)
        x = tl.load(A + i)
        y = tl.load(A + i + S)
        z = tl.load(A + i + 2 * S)
        for j in tl.static_range(2):
            base = i + 24 * S * j
            acc = x * tl.load(B + base) + y * tl.load(B + base + S)
            tl.store(Y + i + S * j, acc + z * tl.load(B + base + 2 * S))


def two(a, b, y):
    m = a.shape[0]
    s = a.stride(2)
    if (
        a.shape != (m, 1, 3)
        or b.shape != (m, 3, 2)
        or y.shape != (m, 1, 2)
        or not 1024 <= m <= s < 2**20
        or m % 1024
        or a.device.type != "npu"
        or a.stride(0) != 1
        or b.stride() != (1, s, 24 * s)
        or y.stride(0) != 1
        or y.stride(2) != s
        or not all(t.dtype == torch.float32 and t.device == a.device for t in (a, b, y))
        or torch._C._overlaps(a, y)
        or torch._C._overlaps(b, y)
    ):
        return
    block = 2048
    if m % block:
        block = 1024
    dpfx_bispectrum_pair[(min(cores, m // block),)](a, b, y, s, m, block, **opt)
    return y
