"""Move dense tensor planes, apply ordered type maps, assemble columns and reduce edge counts."""

import functools
import math

import torch
import triton
import triton.language as tl
from flag_gems.utils import libentry

from .common import cores, opt


@libentry(cache_binding=True)
@triton.jit
def dpfx_move(
    X,
    Y,
    OUT,
    IX,
    IY,
    M,
    W: tl.constexpr,
    R: tl.constexpr,
    P: tl.constexpr,
    Q: tl.constexpr,
    D: tl.constexpr,
    ADD: tl.constexpr,
):
    j = tl.arange(0, R * W)
    ix = tl.load(IX + j)
    if ADD:
        iy = tl.load(IY + j)
    for p in range(tl.program_id(0), M // R, tl.num_programs(0)):
        if P:
            x = tl.reshape(
                tl.load(X + tl.arange(0, W)[:, None] * M + p * R + tl.arange(0, R)[None, :]),
                (W * R,),
            )
        else:
            x = tl.load(X + p * R * W + j)
        y = tl.gather(x, ix, axis=0)
        if ADD:
            if Q:
                t = tl.reshape(
                    tl.load(Y + tl.arange(0, W)[:, None] * M + p * R + tl.arange(0, R)[None, :]),
                    (W * R,),
                )
            else:
                t = tl.load(Y + p * R * W + j)
            y += tl.gather(t, iy, axis=0)
        if D:
            tl.store(
                OUT + tl.arange(0, W)[:, None] * M + p * R + tl.arange(0, R)[None, :],
                tl.reshape(y, (W, R)),
            )
        else:
            tl.store(OUT + p * R * W + j, y)


@functools.lru_cache(maxsize=192)
def lookup(shape, src, dst, dim, r, device):
    # Only static layout metadata. No input values enter the tables.
    m = shape[dim]
    size = list(shape)
    size[dim] = r

    def off(st):
        step = [v // m * r if st[dim] == 1 and v >= m else v for v in st]
        return torch.arange(r * math.prod(shape) // m).as_strided(size, step).flatten()

    return off(src)[off(dst).argsort()].int().contiguous().to(device)


def dense(t):
    step = 1
    for s, n in sorted(zip(t.stride(), t.shape)):
        if n > 1:
            if s != step:
                return False
            step *= n
    return True


def move(x, y, add, inplace=False):
    if x.shape != y.shape or not (dense(x) and dense(y)) or x.ndim < 2:
        return
    m = max(x.shape)
    k = tuple(x.shape).index(m)
    w = x.numel() // m
    if w < 2 or w > 128 or m < 2048 or m % 64:
        return
    if x.stride(k) not in (1, w) or y.stride(k) not in (1, w):
        return
    if add:
        if x.stride() == y.stride():
            return
        o = x if inplace else torch.empty_like(x)
    else:
        o = y
    r = 64 if w == 128 else min(256, 4096 // triton.next_power_of_2(w))
    if m % r:
        return

    def lut(t):
        return lookup(tuple(t.shape), t.stride(), o.stride(), k, r, t.device)

    a = lut(x)
    dpfx_move[(min(cores, m // r),)](
        x,
        y,
        o,
        a,
        lut(y) if add else a,
        m,
        w,
        r,
        x.stride(k) == 1,
        add and y.stride(k) == 1,
        o.stride(k) == 1,
        add,
        **opt,
    )
    return o


@libentry(cache_binding=True)
@triton.jit
def dpfx_column_scale(X, Y, OUT, M, H: tl.constexpr, R: tl.constexpr):
    for p in range(tl.program_id(0), M // R * H, tl.num_programs(0)):
        c = p % H
        u = c * M + p // H * R + tl.arange(0, R)
        tl.store(OUT + u, tl.load(X + u) * tl.load(Y + c))


def column(x, y, stable):
    if (
        x.ndim == 2
        and y.shape == (x.size(1),)
        and y.is_contiguous()
        and x.T.is_contiguous()
        and x.size(0) % 1024 == 0
    ):
        o = x.new_empty(x.size(1), x.size(0)).T if stable else torch.empty_like(x)
        dpfx_column_scale[(cores,)](x, y, o, x.shape[0], x.shape[1], 1024, **opt)
        return o


@libentry(cache_binding=True)
@triton.jit
def dpfx_index_select(
    X, IDX, OUT, M, C: tl.constexpr, H: tl.constexpr, B: tl.constexpr, PAD: tl.constexpr
):
    j = tl.arange(0, PAD)
    lut = tl.load(X + j, j < C * H, other=0)
    for p in range(tl.program_id(0), M // B, tl.num_programs(0)):
        i = p * B + tl.arange(0, B)
        k = tl.load(IDX + i).to(tl.int32)
        k = tl.where((k >= 0) & (k < C), k, 0)
        if H == 1:
            v = tl.gather(lut.to(tl.float32), k, axis=0).to(tl.int32)
            tl.store(OUT + i, v)
        else:
            a = tl.arange(0, H)
            ix = tl.reshape(k[None, :] * H + a[:, None], (H * B,))
            vals = tl.gather(lut, ix, axis=0)
            tl.store(OUT + a[:, None] * M + i[None, :], tl.reshape(vals, (H, B)))


@libentry(cache_binding=True)
@triton.jit
def dpfx_edge_count(X, Y, M, B: tl.constexpr):
    a = tl.full((B,), 0, tl.int32)
    for s in range(0, M // B):
        a += tl.load(X + s * B + tl.arange(0, B))
    tl.store(Y, tl.sum(a, 0))


def select(x, dim, index):
    # Only the prevalidated DPA4 type domain is routed here.
    m = index.numel()
    if (
        index.dim() != 1
        or index.device != x.device
        or x.device.type != "npu"
        or index.dtype not in (torch.int32, torch.int64)
        or not index.is_contiguous()
        or m < 2048
        or m % 1024
        or m > 2**20
    ):
        return
    if x.shape == (119,) and dim == 0 and x.dtype == torch.int32 and x.is_contiguous():
        h, b = 1, 1024
        y = x.new_empty(m)
    elif x.shape == (35, 119) and dim == 1 and x.dtype == torch.float32 and x.T.is_contiguous():
        h, b = 35, 128
        y = x.new_empty(h, m)
    else:
        return
    dpfx_index_select[(min(cores, m // b),)](
        x, index, y, m, 119, h, b, triton.next_power_of_2(119 * h), **opt
    )
    return y


@libentry(cache_binding=True)
@triton.jit
def dpfx_feature_tail(A, B, C, D, E, F, G, OUT, M, T: tl.constexpr, COPY: tl.constexpr):
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    for q in range(pid, M * 16 // T, grid):
        i = q * T + tl.arange(0, T)
        tl.store(OUT + i, tl.load(A + i))
        tl.store(OUT + 22 * M + i, tl.load(D + i))
    for q in range(pid, M * 4 // T, grid):
        i = q * T + tl.arange(0, T)
        tl.store(OUT + 16 * M + i, tl.load(B + i))
    for q in range(pid, M * 2 // T, grid):
        i = q * T + tl.arange(0, T)
        tl.store(OUT + 20 * M + i, tl.load(C + i))
    for q in range(pid, M // T, grid):
        i = q * T + tl.arange(0, T)
        tl.store(OUT + 38 * M + i, tl.load(E + i))
        tl.store(OUT + 39 * M + i, tl.load(F + i))
    if COPY:
        for q in range(pid, M * 35 // T, grid):
            i = q * T + tl.arange(0, T)
            tl.store(OUT + 40 * M + i, tl.load(G + i))


def columns(parts, dim=0, *, out):
    if dim != 0 or out.dim() != 2 or len(parts) not in (6, 7):
        return
    n = out.size(1)
    if (
        out.shape != ((75 if len(parts) == 7 else 40), n)
        or n % 2048
        or n < 2048
        or n > 65536
        or not out.is_contiguous()
    ):
        return
    if out.dtype != torch.float32 or out.device.type != "npu":
        return
    if any(
        p.size() != (w, n)
        or p.device != out.device
        or p.dtype != out.dtype
        or not p.is_contiguous()
        or torch._C._overlaps(p, out)
        for p, w in zip(parts, (16, 4, 2, 16, 1, 1, 35))
    ):
        return
    dpfx_feature_tail[(cores,)](*parts[:6], parts[-1], out, n, 2048, len(parts) == 7, **opt)
    return out


@triton.jit
def _offset(
    i,
    P: tl.constexpr,
    A: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
    J: tl.constexpr,
    K: tl.constexpr,
):
    if P == 0:
        return i
    if P == 1:
        return (i // K) * B + (i % K) * C
    return (i // (J * K)) * A + ((i // K) % J) * B + (i % K) * C


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["N", "V"])
def dpfx_map(
    X,
    Y,
    OUT,
    N,
    V,
    OP: tl.constexpr,
    SC: tl.constexpr,
    J: tl.constexpr,
    K: tl.constexpr,
    PX: tl.constexpr,
    AX: tl.constexpr,
    BX: tl.constexpr,
    CX: tl.constexpr,
    PY: tl.constexpr,
    AY: tl.constexpr,
    BY: tl.constexpr,
    CY: tl.constexpr,
    PO: tl.constexpr,
    AO: tl.constexpr,
    BO: tl.constexpr,
    CO: tl.constexpr,
    T: tl.constexpr,
):
    for block in range(tl.program_id(0), tl.cdiv(N, T), tl.num_programs(0)):
        i = block * T + tl.arange(0, T)
        mask = i < N
        x = tl.load(X + _offset(i, PX, AX, BX, CX, J, K), mask, other=0.0)
        if OP == 0:
            z = x
        else:
            if SC:
                y = V
            else:
                y = tl.load(Y + _offset(i, PY, AY, BY, CY, J, K), mask, other=1.0)
            if OP == 1:
                z = x + y
            elif OP == 2:
                z = x * y
            elif OP == 3:
                z = x - y
            else:
                z = x / y
        tl.store(OUT + _offset(i, PO, AO, BO, CO, J, K), z, mask)


@functools.lru_cache(4096)
def plan(xshape, xst, yshape, yst, copy):
    ndim = max(len(xshape), len(yshape))

    def pad(s, v):
        return (v,) * (ndim - len(s)) + s

    dims = []
    for a, b, u, v in zip(pad(xshape, 1), pad(yshape, 1), pad(xst, 0), pad(yst, 0)):
        if a != b and min(a, b) != 1:
            return
        n = max(a, b)
        if n <= 1:
            continue
        su = u if a > 1 else 0
        sv = v if b > 1 else 0
        if dims and dims[-1][1:] == (su * n, sv * n):
            dims[-1] = (dims[-1][0] * n, su, sv)
        else:
            dims.append((n, su, sv))
    if len(dims) > 3:
        return
    dims = [(1, 0, 0)] * (3 - len(dims)) + dims
    OUTER, J, K = [d[0] for d in dims]

    def desc(x):
        if all(n == 1 or s == z for (n, *_), s, z in zip(dims, x, (J * K, K, 1))):
            return (0, 0, 0, 0)
        return (1 if OUTER == 1 else 2, *x)

    return J, K, desc(tuple(d[1] for d in dims)), desc(tuple(d[2] for d in dims))


def safe(t):
    return (
        t.dtype == torch.float32
        and t.device.type == "npu"
        and t.layout == torch.strided
        and not t.is_neg()
        and not t.is_conj()
        and 0 < t.numel() < 2**30
        and sum((a - 1) * s for a, s in zip(t.shape, t.stride())) < 2**30
    )
