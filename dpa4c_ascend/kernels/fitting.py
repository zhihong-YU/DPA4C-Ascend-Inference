"""SiLU, residual, atomic energies and adjoints for the frozen fitting head."""

import triton
import triton.language as tl
from flag_gems.utils import libentry

from .common import hf_round


@libentry(cache_binding=True)
@triton.jit
def dpfx_bias(
    A,
    B,
    X,
    OUT,
    DER,
    M,
    W: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    RES: tl.constexpr,
):
    for block in range(tl.program_id(0), tl.cdiv(M, R) * (W // T), tl.num_programs(0)):
        i = block // (W // T) * R + tl.arange(0, R)
        j = block % (W // T) * T + tl.arange(0, T)
        idx = i[:, None] * W + j[None, :]
        ok = i[:, None] < M
        p = tl.load(A + idx, ok, other=0.0) + tl.load(B + j)[None, :]
        sig = 1.0 / (1.0 + tl.exp(-p))
        y = p * sig
        if RES:
            y += tl.load(X + idx, ok, other=0.0)
        tl.store(OUT + idx, y, ok)
        tl.store(DER + idx, sig * (1.0 + (1.0 - sig) * p), ok)


@libentry(cache_binding=True)
@triton.jit
def dpfx_silu(
    Y, B, X, V, D, M, H: tl.constexpr, R: tl.constexpr, T: tl.constexpr, SKIP: tl.constexpr
):
    for p in range(tl.program_id(0), M // R * (H // T), tl.num_programs(0)):
        row = p // (H // T)
        j = p % (H // T) * T + tl.arange(0, T)
        off = (row * R + tl.arange(0, R))[:, None] * H + j[None, :]
        a = tl.load(Y + off) + tl.load(B + j)[None, :]
        sig = 1.0 / (1.0 + tl.exp(-a))
        z = a * sig
        if SKIP:
            z += tl.load(X + off)
        tl.store(V + off, z)
        tl.store(D + off, sig * (1.0 + (1.0 - sig) * a))


@libentry(cache_binding=True)
@triton.jit
def dpfx_last(
    Y, BIAS, X, HEAD, ENERGY, PRE, M, H: tl.constexpr, R: tl.constexpr, HF: tl.constexpr = False
):
    # PRE is the last-layer adjoint per unit output. The external cotangent
    # is applied after the row-independent GEMM in the following backward.
    for p in range(tl.program_id(0), M // R, tl.num_programs(0)):
        i = p * R + tl.arange(0, R)
        j = tl.arange(0, H)
        off = i[:, None] * H + j[None, :]
        h = tl.load(HEAD + j)
        val = tl.load(Y + off) + tl.load(BIAS + j)[None, :]
        sig = 1.0 / (1.0 + tl.exp(-val))
        z = val * sig + tl.load(X + off)
        tl.store(ENERGY + i, tl.sum(z * h[None, :], 1))
        g = (sig * (1.0 + (1.0 - sig) * val)) * h[None, :]
        if HF:
            g = hf_round(g)
        tl.store(PRE + off, g)


@libentry(cache_binding=True)
@triton.jit
def dpfx_residual(
    A, SKIP, HEAD, SLOPE, Z, TMP, M, W: tl.constexpr, B: tl.constexpr, K: tl.constexpr
):
    # K=2 head only, 1 includes head residual, 0 adds previous layer's residual.
    for p in range(tl.program_id(0), M // B, tl.num_programs(0)):
        i = p * B + tl.arange(0, B)
        j = tl.arange(0, W)
        u = i[:, None] * W + j[None, :]
        if K == 2:
            v = tl.load(A + i)[:, None] * tl.load(HEAD + j)[None, :]
        elif K == 3:
            v = (tl.load(A + u) + tl.load(HEAD + j)[None, :]) * tl.load(SKIP + i)[:, None]
            tl.store(TMP + u, v)
        elif K == 1:
            v = tl.load(A + u) + tl.load(SKIP + i)[:, None] * tl.load(HEAD + j)[None, :]
            tl.store(TMP + u, v)
        else:
            v = tl.load(A + u) + tl.load(SKIP + u)
        tl.store(Z + u, v * tl.load(SLOPE + u))


@libentry(cache_binding=True)
@triton.jit
def dpfx_hidden_grad(A, H, D, DZ, TMP, M, R: tl.constexpr, W: tl.constexpr, HF: tl.constexpr):
    for p in range(tl.program_id(0), M // R, tl.num_programs(0)):
        i = p * R + tl.arange(0, R)
        j = tl.arange(0, W)
        u = i[:, None] * W + j[None, :]
        v = tl.load(A + u) + tl.load(H + j)[None, :]
        tl.store(TMP + u, v)
        g = v * tl.load(D + u)
        if HF:
            g = hf_round(g)
        tl.store(DZ + u, g)
