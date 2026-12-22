"""Bounded-memory CPU reference for a complete nonperiodic carbon frame.

The frozen DPA4C model forms each center's descriptor in one hop. We split the
centers, use the original model's radial, descriptor and fitting functions, and
accumulate both ends of every edge in full-frame coordinates. The spatial tree
is independent of the NPU's lattice stencil.
"""

from contextlib import nullcontext
from unittest.mock import patch
import torch
from .lattice import independent_pairs


@torch.enable_grad()
def evaluate(art, x, t, chunk=512):
    from deepmd.kernels.cuda.dpa4c import graph_compress as gc

    assert x.device.type == t.device.type == "cpu" and x.dtype == torch.float32
    assert (t == art.elements.index("C")).all() and x.shape == (len(t), 3)
    n = len(t)
    pairs, _ = independent_pairs(x.numpy())
    i, j = torch.from_numpy(pairs).T.long()
    code = torch.cat((i * n + j, j * n + i)).sort().values
    dest, src = torch.div(code, n, rounding_mode="floor"), torch.remainder(code, n)
    ends = torch.bincount(dest, minlength=n).cumsum(0)
    del i, j, code, pairs
    desc = art.descriptor
    fit = art.fitting

    def direct(_table, radius, _step, _maximum, _channels):
        basis = desc.radial_basis.call(radius[:, None])
        hidden = desc.radial_embedding.call_hidden(basis)
        return torch.cat(
            (desc.radial_embedding.call_output(hidden), desc.radial_mode_head(hidden)), -1
        )

    ctx = nullcontext() if art.compressed else patch.object(gc, "_table_lookup", direct)
    scalars = desc._compression_scalars if art.compressed else (1.0, 6.0, 6.0, art.eps, 0.25)
    raw = torch.empty(n, dtype=torch.float64)
    outgoing = x.new_zeros(n, 3)
    incoming = x.new_zeros(n, 3)
    virial = x.new_zeros(n, 3, 3)
    with ctx:
        head = 0
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            stop = int(ends[end - 1])
            a, b = src[head:stop], dest[head:stop]
            vec = (x[a] - x[b]).requires_grad_()
            # In a monoatomic cluster the source type is always carbon. Source
            # positions and force destinations are taken from the full frame.
            local = b - start
            cur = gc._cpu_descriptor(
                vec,
                torch.stack((local, local)),
                torch.ones_like(a, dtype=torch.bool),
                None,
                None,
                t[start:end],
                *art.tensors,
                True,
                3,
                *scalars,
            )
            for w, bias, res in zip(fit.weights, fit.biases, fit.residuals, strict=True):
                value = torch.nn.functional.silu(cur @ w + bias)
                cur = value + cur if res and w.size(0) == w.size(1) else value
            energy = cur @ fit.head_weight[:, None]
            g = torch.autograd.grad(energy.sum(), vec)[0]
            raw[start:end] = energy.detach().reshape(-1).double()
            incoming.index_add_(0, a, g)
            outgoing.index_add_(0, b, g)
            virial.index_add_(0, a, -g[:, :, None] * vec.detach()[:, None, :])
            head = stop
    assert head == len(src)
    if fit.head_bias.numel():
        raw += fit.head_bias.detach().double().reshape(())
    result = {
        "energy": (raw + art.bias[t].view(-1)).sum(),
        "force": outgoing - incoming,
        "virial": virial.sum(0),
    }
    for value in result.values():
        if not torch.isfinite(value).all():
            raise FloatingPointError("Non-finite CPU reference")
    return result


def carbon_reference(artifact, x, t):
    batches = [evaluate(artifact, v, z) for v, z in zip(x, t, strict=True)]
    return {k: torch.stack([q[k] for q in batches]).double().numpy() for k in batches[0]}
