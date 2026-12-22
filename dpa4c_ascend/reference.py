"""Independent CPU references for validating inference on the same frozen model."""

from __future__ import annotations

import torch

from .model import Artifact


def _canonical(art: Artifact, x, types, scalars):
    """Form edge force and virial with the canonical DeePMD CPU descriptor and autograd."""
    from deepmd.kernels.cuda.dpa4c.graph_compress import _cpu_descriptor

    batch, n = x.shape[:2]
    delta = x[:, None, :, :] - x[:, :, None, :]
    sq = (delta * delta).sum(-1)
    frame, dst, src = torch.where((sq < 36.0) & (sq > 0.0))
    src = src + frame * n
    dst = dst + frame * n
    r = x.reshape(-1, 3)
    vec = (r[src] - r[dst]).requires_grad_()
    cur = _cpu_descriptor(
        vec,
        torch.stack((src, dst)),
        torch.ones_like(src, dtype=torch.bool),
        None,
        None,
        types,
        *art.tensors,
        True,
        3,
        *scalars,
    )
    fit = art.fitting
    for weight, bias, residual in zip(fit.weights, fit.biases, fit.residuals, strict=True):
        value = torch.nn.functional.silu(cur @ weight + bias)
        cur = value + cur if residual and weight.size(0) == weight.size(1) else value
    raw = cur @ fit.head_weight[:, None]
    g = torch.autograd.grad(raw.sum(), vec)[0]
    force = x.new_zeros(batch * n, 3).index_add_(0, dst, g) - x.new_zeros(batch * n, 3).index_add_(
        0, src, g
    )
    stress = -g[:, :, None] * vec.detach()[:, None, :]
    virial = x.new_zeros(batch * n, 3, 3).index_add_(0, src, stress).view(batch, n, 9).sum(1)
    energies = raw.detach().double()
    if fit.head_bias.numel():
        energies += fit.head_bias.double()
    energy = (energies + art.bias[types, None]).view(batch, n).sum(1)
    return dict(energy=energy, force=force, virial=virial), src.numel()


@torch.enable_grad()
def evaluate(art: Artifact, x: torch.Tensor, types: torch.Tensor, chunk: int = 64):
    """Use the original .pt forward or the canonical .pt2 descriptor and fitting net."""
    if chunk < 1 or x.device.type != "cpu" or types.device.type != "cpu" or not len(x):
        raise ValueError("Expected nonempty CPU inputs and positive chunk size")
    outputs = {"energy": [], "force": [], "virial": []}
    shape = {"energy": (), "force": (32, 3), "virial": (3, 3)}
    for a, z in zip(x.split(chunk), types.view(-1, 32).split(chunk), strict=True):
        a, z = a.contiguous(), z.contiguous()
        if art.compressed:
            result, _ = _canonical(art, a, z.flatten(), art.descriptor._compression_scalars)
        else:
            result = art.model(a, z)
        for key, rows in outputs.items():
            rows.append(result[key].detach().reshape(len(a), *shape[key]))
    return {key: torch.cat(parts) for key, parts in outputs.items()}
