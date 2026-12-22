"""Evaluate both the Bessel features and the radial derivative of the gated network."""

import triton
import triton.language as tl
from flag_gems.utils import libentry

from .common import hf_round


@libentry(cache_binding=True)
@triton.jit
def dpfx_raw_basis(R, F, OUT, E, B: tl.constexpr, HF: tl.constexpr, LIMIT):
    k = tl.arange(0, 16)
    freq = tl.load(F + k)
    rows = tl.load(LIMIT)
    for p in range(tl.program_id(0), rows // B, tl.num_programs(0)):
        i = p * B + tl.arange(0, B)
        r = tl.load(R + i)
        x = r[:, None] * freq[None, :]
        t = x / 3.141592653589793
        a = t * 3.141592653589793
        (sn, cs) = (tl.sin(a), tl.cos(a))
        val = freq[None, :] * (sn / a)
        g = (cs - sn / a) * (freq[None, :] / a) * freq[None, :]
        off = i[:, None] * 16 + k[None, :]
        if HF:
            val = hf_round(val)
            g = hf_round(g)
        tl.store(OUT + off, val)
        tl.store(OUT + E * 16 + off, g)


@libentry(cache_binding=True)
@triton.jit
def dpfx_gate_tangent(X, H, E, W: tl.constexpr, B: tl.constexpr, HF: tl.constexpr, LIMIT):
    # The matrices have 384 aligned columns. Only the 344 real ones use SwiGLU.
    cols = tl.arange(0, 344)
    rows = tl.load(LIMIT)
    for p in range(tl.program_id(0), rows // B, tl.num_programs(0)):
        i = p * B + tl.arange(0, B)
        j = i[:, None] * 2 * W + cols[None, :]
        a = tl.load(X + j)
        u = tl.load(X + j + W)
        da = tl.load(X + j + E * 2 * W)
        du = tl.load(X + j + E * 2 * W + W)
        sig = 1.0 / (1.0 + tl.exp(-a))
        t = a * sig
        off = i[:, None] * W + cols[None, :]
        v = t * u
        gg = sig * (1.0 + a * (1.0 - sig))
        grad = t * du + gg * u * da
        if HF:
            v = hf_round(v)
            grad = hf_round(grad)
        tl.store(H + off, v)
        tl.store(H + E * W + off, grad)
