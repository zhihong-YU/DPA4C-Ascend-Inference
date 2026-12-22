"""Build the live pair list and run the two projections without a host readback."""

import torch
import triton
import triton.language as tl
from flag_gems.utils import libentry

from ..bridge import native


def compact(r, key, atoms):
    # Six frames occupy 3072 half-neighbour slots. Use four frames for
    # smaller graphs, where the number of frames is a power of two.
    chunk = 192 if atoms % 192 == 0 else 128
    e = atoms * 16
    t = chunk * 16
    if e % t or r.numel() != e or key.numel() != 2 * e:
        raise ValueError("Invalid pair buffer size")
    radii = torch.empty_like(r)
    ids = torch.empty_like(key)
    counts = key.new_empty(e // t, 8)
    native()("compact", (r, key, radii, ids, counts), e, t, 0, min(24, e // t))
    return radii, ids, counts[:, 0], chunk


@libentry(cache_binding=True)
@triton.jit
def dpfx_sparse_mm(
    A,
    B,
    C,
    LIMIT,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TB: tl.constexpr,
):
    live = tl.load(LIMIT)
    end = live // BM * (N // BN) * 2
    for p in range(tl.program_id(0), end, tl.num_programs(0)):
        row = p // (N // BN) * BM
        row += tl.where(row >= live, M // 2 - live, 0)
        m = row + tl.arange(0, BM)
        n = p % (N // BN) * BN + tl.arange(0, BN)
        acc = tl.full((BM, BN), 0.0, tl.float32)
        for j in range(K // BK):
            k = j * BK + tl.arange(0, BK)
            a = tl.load(A + m[:, None] * K + k[None, :])
            if TB:
                b = tl.trans(tl.load(B + n[:, None] * K + k[None, :]))
            else:
                b = tl.load(B + k[:, None] * N + n[None, :])
            acc = tl.dot(a, b, acc, input_precision="ieee")
        if K == 384:
            # The second projection places each 160-vector directly beside
            # its own tangent. The next kernel reads the pair with one DMA.
            tangent = tl.where(row >= M // 2, 1, 0)
            local = m - tangent * (M // 2)
            dst = 2 * local + tangent
            tl.store(C + dst[:, None] * N + n[None, :], acc)
        else:
            tl.store(C + m[:, None] * N + n[None, :], acc)


def project(x, weight, out, limit):
    """Project the live rows of both halves, interleaving the final projection."""
    m, k = x.shape
    n = weight.size(1)
    bm, bn, bk = (128, 256, 16) if k == 16 else (128, 160, 128)
    if (
        (k, n) not in ((16, 768), (384, 160))
        or m % 512
        or weight.size(0) != k
        or not x.is_contiguous()
        or not out.is_contiguous()
        or out.shape != (m, n)
        or not (weight.is_contiguous() or weight.T.is_contiguous())
    ):
        raise ValueError("Incompatible sparse projection")
    dpfx_sparse_mm[(24,)](
        x,
        weight,
        out,
        limit,
        m,
        n,
        k,
        bm,
        bn,
        bk,
        not weight.is_contiguous(),
        num_stages=2,
        enable_fp_fusion=False,
    )
