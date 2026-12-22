"""Fold only immutable model parameters. Edges, coordinates and types remain runtime inputs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .model import Artifact, require


def nearest(x: torch.Tensor) -> torch.Tensor:
    """Round a contiguous FP32 matrix to 11 stored fraction bits, ties to even."""
    u = x.contiguous().view(torch.int32)
    return ((u + 2047 + ((u >> 12) & 1)) & -4096).view(torch.float32)


def cubic_table(c: torch.Tensor, step: float, segments: int) -> torch.Tensor:
    """Hermite coefficients of the radial quintic times its smooth cutoff.

    The four coefficients represent local powers of the radius difference.
    Evaluation and differentiation use the same polynomial. Each half of a
    split interval has its own origin and preserves both endpoint derivatives.
    """
    require(
        c.ndim == 4 and c.shape[-2] == 6 and segments in (1, 2) and step > 0,
        "Expected pair × interval × 6 × channel quintic coefficients",
    )
    a, b, d, e, f, g = c.double().unbind(-2)
    h = step / segments
    origins = torch.arange(c.size(1), dtype=torch.float64, device=c.device)[None, :, None] * step

    def sample(x):
        value = a + x * (b + x * (d + x * (e + x * (f + x * g))))
        slope = b + x * (2 * d + x * (3 * e + x * (4 * f + 5 * x * g)))
        t = ((origins + x) / 6.0).clamp(0.0, 1.0)
        q = 1.0 - t
        w = q.pow(4) * (1.0 + t * (4.0 + t * (10.0 + t * (20.0 + 35.0 * t))))
        dw = (-280.0 / 6.0) * q.pow(3) * t.pow(4)
        return value * w, slope * w + value * dw

    pieces = []
    left, dl = sample(0.0)
    for j in range(segments):
        right, dr = sample(h * (j + 1))
        secant = (right - left) / h
        quad = (3 * secant - 2 * dl - dr) / h
        cubic = (dl + dr - 2 * secant) / (h * h)
        pieces.append(torch.stack((left, dl, quad, cubic), -2).float())
        left, dl = right, dr
    return torch.stack(pieces, 2).flatten(1, 2)


def spline(art: Artifact, pairs: torch.Tensor, segments: int) -> torch.Tensor:
    coeff, film, mix = art.tensors[:3]
    n = coeff.size(0)
    size = len(pairs) * n * segments * 4 * 128
    require(size < 2**30, "The selected element set exceeds the spline index range")
    # The archive stores the four low coefficients and two high coefficients separately.
    grid = coeff.double()
    grid = torch.cat((grid[:, :528].view(n, 132, 4), grid[:, 528:].view(n, 132, 2)), dim=2)
    table = torch.empty(len(pairs), n * segments, 4, 128, dtype=torch.float32)
    # Fold FiLM and the four ordered pair modes in double, in bounded CPU batches.
    for start in range(0, len(pairs), 8):
        sel = pairs[start : start + 8]
        f = film[sel].double()
        value = grid[None, :, :128] * f[:, None, :, 0, None] + torch.einsum(
            "phr,nrk->pnhk", mix[sel].double(), grid[:, 128:]
        )
        value[:, :, :, 0] += f[:, None, :, 1]
        cubic = cubic_table(value.transpose(2, 3).contiguous().float(), art.step, segments)
        # Each vector repeat reads 64 channels across all four coefficients.
        table[start : start + len(sel)].copy_(
            cubic.unflatten(-1, (2, 64)).transpose(-2, -3).reshape_as(cubic)
        )
    return table


def radial(art: Artifact, pairs, hf32, device):
    freq, film, mix = art.tensors[:3]
    desc = art.descriptor
    pair = torch.cat((film[pairs], mix[pairs]), -1).transpose(1, 2).contiguous()[:, None]
    w0 = desc.radial_embedding.layers[0].w
    w1 = desc.radial_embedding.layers[1].w
    modes = desc.radial_mode_head.w
    # Padding preserves the two SwiGLU halves separately. Each mode is broadcast
    # over one Ascend vector block in the ordered pair kernel.
    a = F.pad(w0.view(16, 2, 344), (0, 40)).view(16, 768)
    b = F.pad(torch.cat((w1, modes.repeat_interleave(8, dim=1)), dim=1), (0, 0, 0, 40))
    if hf32:
        a, b = nearest(a), nearest(b)
    return pair.to(device), (
        freq.flatten().contiguous().to(device),
        a.to(device),
        b.T.contiguous().to(device).T,
    )


def couplings(art, device):
    from deepmd.kernels.cuda.dpa4c import graph_compress as gc

    profile = gc.descriptor_profile(128, 3, False)
    entries, values = art.tensors[6].long(), art.tensors[7].float()

    def decode(start, length):
        sub = entries[start : start + length]
        return tuple((sub >> shift) & 255 for shift in (0, 8, 16))

    result = []
    for r in gc.coupling_records(128, 3)[0]:
        a, b, c = r.degrees
        coeff = torch.zeros((2 * a + 1, 2 * b + 1, 2 * c + 1), dtype=torch.float32)
        i, n = r.nonzero_begin, r.nonzero_count
        coeff[decode(i, n)] = values[i : i + n]
        i, n = r.probe_begin, r.probe_count
        x, y, z = decode(i, n)
        order = (x * profile.ranks[b - 1] + y) * profile.ranks[c - 1] + z
        inv = order.argsort()
        require(
            torch.equal(order[inv], torch.arange(order.numel())), "Unexpected Gaunt channel map"
        )
        w = values[i : i + n]
        maps = (
            (order.int().to(device), w.contiguous().to(device)),
            (inv.int().to(device), w[inv].to(device)),
        )
        result.append((a - 1, b - 1, c - 1, r.coordinate, coeff.to(device), maps))
    return result, profile.bispectrum_base, gc._closed_form_222_coordinate(profile)


@dataclass(frozen=True)
class Parameters:
    hf32: bool
    coeff: torch.Tensor
    mlp: tuple | None
    step: float
    eps: float
    ntypes: int
    remap: torch.Tensor
    type_code: torch.Tensor
    readout: tuple
    coupling: tuple
    trace_scale: torch.Tensor
    layers: tuple
    adjoints: tuple
    head: torch.Tensor
    head_bias: torch.Tensor | None


@torch.no_grad()
def prepare(art: Artifact, active, hf32: bool, device) -> Parameters:
    from deepmd.kernels.cuda.dpa4c import graph_compress as gc

    species = torch.unique(torch.as_tensor(active, device="cpu", dtype=torch.long), sorted=True)
    nt = art.tensors[3].size(0)
    require(
        0 < len(species) <= 35 and species[0] >= 0 and species[-1] < nt - 1,
        "Invalid active elements",
    )
    require(
        art.compressed or len(species) <= 16,
        "The uncompressed pair bank supports up to 16 elements",
    )
    remap = torch.full((nt,), -1, dtype=torch.int32)
    remap[species] = torch.arange(len(species), dtype=torch.int32)
    pairs = (species[:, None] * nt + species[None, :]).flatten()
    segments = 1
    if art.compressed:
        segments = 1 if hf32 else 2
        coeff = spline(art, pairs, segments).to(device)
        mlp = None
    else:
        coeff, mlp = radial(art, pairs, hf32, device)

    # Absorb the output calibration, the invariant scale and fixed species
    # projection in the first affine layer. Its padded input width is 448.
    fit = art.fitting
    mean, inv = art.tensors[8:10]
    linear = fit.weights[0].double() * inv.double()[:, None]
    offset = fit.biases[0].double() - mean.double() @ linear
    linear = linear.float()
    scales = [
        -gc._INV_SQRT_FIVE * (1.0 if i == j else math.sqrt(2.0))
        for i in range(8)
        for j in range(i, 8)
        for _ in range(2)
    ]
    linear[301:373] *= torch.tensor(scales, dtype=torch.float32)[:, None]
    embedded = (art.tensors[3][species].double() @ linear[413:].double()).float()
    w0 = F.pad(torch.cat((linear[:413], embedded)), (0, 0, 0, 35 - len(species)))
    types = torch.zeros((nt, 35), dtype=torch.float32)
    types[species, torch.arange(len(species))] = 1.0
    layers = ((w0.to(device), offset.float().to(device)),) + tuple(
        (w.to(device), b.to(device)) for w, b in zip(fit.weights[1:], fit.biases[1:], strict=True)
    )
    adjoints = tuple(
        nearest(w).to(device) if hf32 else layers[i][0] for i, w in enumerate(fit.weights[1:], 1)
    )
    readout = []
    for idx, rows, cols in ((0, 16, 16), (2, 8, 8), (4, 16, 8), (6, 8, 2)):
        w = art.tensors[4][idx, :rows, :cols].contiguous()
        # The device's K=2 adjoint rounds ties away from zero.
        grad = (
            ((w.view(torch.int32) + 2048) & -4096).view(torch.float32) if hf32 and cols == 2 else w
        )
        readout.append((grad.to(device), w.T.contiguous().to(device)))
    scale = torch.tensor(
        [1.0, math.sqrt(3.0), math.sqrt(3.0), 1.0], device=device, dtype=torch.float32
    ) * (-gc._BIS222_SCALE)
    return Parameters(
        hf32,
        coeff,
        mlp,
        art.step / segments,
        art.eps,
        len(species),
        remap.to(device),
        types.to(device),
        tuple(readout),
        couplings(art, device),
        scale,
        layers,
        adjoints,
        fit.head_weight.to(device),
        fit.head_bias.double() if fit.head_bias.numel() else None,
    )
