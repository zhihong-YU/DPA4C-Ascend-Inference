"""DPA4C invariants. The feature buffer belongs to one graph during capture."""

import torch

from .kernels.angular import (
    dpfx_bispectrum_grad,
    dpfx_gram_l1_grad,
    dpfx_gram_l2_grad,
    dpfx_gram_l3,
    dpfx_gram_l3_grad,
    dpfx_gram_upper,
)
from .kernels.common import cores, opt
from .kernels.projections import dpfx_project_grad_fp, dpfx_project_grad_hf, quant, small
from .kernels.tensor import STF, Mix, Norm4, Shared, Trace, maps


class FeatureBuffer:
    """Each producer writes an exclusive group of columns in a single 448 x atoms allocation."""

    widths = (128, 136, 36, 1, 72, 16, 4, 2, 16, 1, 1, 35)

    def __init__(self, x, m):
        self.x = x.new_empty(448, m)


class Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weights, hf):
        n, p, c = x.shape
        weight, transpose = weights
        ctx.save_for_backward(weight)
        ctx.hf = hf
        inp = x.permute(2, 1, 0).contiguous().view(c, p * n)
        return (transpose @ inp).view(-1, p, n).permute(2, 1, 0)

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        n, p, k = g.shape
        x = g.permute(2, 1, 0).contiguous().view(k, p * n)
        if k != 2:
            out = w @ x
        else:
            out = x.new_empty(8, p * n)
            if ctx.hf:
                dpfx_project_grad_hf[(cores,)](x, w, out, n * p, 8, 512, False, True, **opt)
            else:
                dpfx_project_grad_fp[(cores // 2,)](x, w, out, n * p, 256, **opt)
        return out.view(-1, p, n).permute(2, 1, 0), None, None


class GauntProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, x, hf):
        ctx.save_for_backward(g)
        if hf:
            x, g = quant(x, 12), quant(g, 12)
        return small(g, x, 2048)

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        return None, w.T @ g, None


def gaunt(coeff, a, b, c, hf):
    value = GauntProjection.apply(coeff.flatten(0, 1), c.squeeze(2).T, hf)
    x = value.reshape(1, coeff.shape[0], coeff.shape[1], c.shape[0]).movedim(-1, 0)
    y = Shared.apply(x, b.transpose(1, 2))
    return Shared.apply(y, a.transpose(1, 2)).flatten(1)


class Gram(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, index, buffer):
        n, d, w = x.shape
        start = {16: 128, 8: 264, 1: 300}[w]
        y = buffer.x[start : start + index.numel()]
        ctx.width = w
        if w == 1:
            a = x.movedim(0, -1).contiguous()
            kernel = dpfx_gram_l3
        else:
            a = x.permute(2, 1, 0).contiguous()
            kernel = dpfx_gram_upper
        ctx.save_for_backward(a)
        kernel[(cores,)](a, index, y, n, w, d, index.numel(), 1024, **opt)
        return y.T

    @staticmethod
    def backward(ctx, grad):
        (a,) = ctx.saved_tensors
        out = torch.empty_like(a)
        w = ctx.width
        kernel, block = {
            16: (dpfx_gram_l1_grad, 512),
            8: (dpfx_gram_l2_grad, 512),
            1: (dpfx_gram_l3_grad, 1024),
        }[w]
        kernel[(cores,)](a, grad.T.contiguous(), out, a.shape[-1], w, block, **opt)
        dx = out.movedim(-1, 0) if w == 1 else out.permute(2, 1, 0)
        return dx, None, None


class Pair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vectors, products, buffer):
        m, n, d = vectors.shape
        a = vectors.permute(1, 2, 0).contiguous()
        b = products.permute(1, 2, 3, 0).contiguous().flatten(0, 1)
        ctx.save_for_backward(a, b)
        y = buffer.x[301:373]
        left = [col.T.unsqueeze(1) for col in a.unbind()]
        right = [b[j::n].permute(2, 1, 0) for j in range(n)]
        # Compute only i <= j. Store the two tensor ranks together.
        for lo in range(0, m, 14336):
            rows = slice(lo, min(lo + 14336, m))
            offset = 0
            for i in range(n):
                for j in range(i, n):
                    torch.bmm(
                        left[i][rows],
                        right[j][rows],
                        out=y[offset : offset + 2, rows].T.unsqueeze(1),
                    )
                    offset += 2
        return y.T

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        m = g.shape[0]
        out = g.T.contiguous()
        da, db = torch.empty_like(a), torch.empty_like(b)
        dpfx_bispectrum_grad[(cores,)](out, b, da, m, 8, 2, 1024, True, True, **opt)
        dpfx_bispectrum_grad[(cores,)](out, a, db, m, 8, 2, 1024, False, True, **opt)
        return da.permute(2, 0, 1), db.view(2, 8, 3, m).permute(3, 0, 1, 2), None


class Assemble(torch.autograd.Function):
    @staticmethod
    def forward(ctx, buffer, *parts):
        if tuple(x.shape[1] for x in parts) != buffer.widths:
            raise RuntimeError("Descriptor layout changed")
        ctx.layout = [True] + [not x.is_contiguous() and x.T.is_contiguous() for x in parts[1:-1]]
        torch.cat([x.T for x in parts[5:]], dim=0, out=buffer.x[373:])
        return buffer.x.T

    @staticmethod
    def backward(ctx, g):
        grads = g.T.contiguous().split(FeatureBuffer.widths, 0)
        return (
            None,
            *(p.T if t else p.T.contiguous() for t, p in zip(ctx.layout, grads[:-1], strict=True)),
            None,
        )


class Readout:
    def __init__(self, params):
        self.params = params
        device = params.head.device
        self.stf = maps(2, device, 128)
        self.triangles = []
        for width in (16, 8, 1):
            i, j = torch.triu_indices(width, width)
            self.triangles.append((i * width + j).int().to(device))

    def __call__(self, leaves, types, buffer):
        p = self.params
        scalar, first, second, third, snorm, anorm = leaves

        def project(x, i):
            return Project.apply(x, p.readout[i], p.hf32)

        aligned = [project(first, 0), project(second, 1), third]
        probes = [project(aligned[0], 2), project(aligned[1], 3), third]
        for i in (0, 1):
            probes[i] = probes[i].permute(2, 1, 0).contiguous().permute(2, 1, 0)
        vectors = probes[0].transpose(1, 2)
        tensors = STF.apply(probes[1], self.stf).movedim(0, -1).contiguous().movedim(-1, 0)
        products = Shared.apply(tensors, vectors)
        frozen, index112, index222 = p.coupling
        parts = {}
        for a, b, c, pos, g, order in frozen:
            value = gaunt(g, probes[a], probes[b], probes[c], p.hf32)
            parts[pos] = Mix.apply(value, order)
        parts[index112] = Pair.apply(vectors, products, buffer)
        parts[index222] = Trace.apply(tensors) * p.trace_scale
        quartic = Norm4.apply(products)
        grams = [
            Gram.apply(x, index, buffer) for x, index in zip(aligned, self.triangles, strict=True)
        ]
        code = p.type_code.T.index_select(1, types).T
        return Assemble.apply(
            buffer,
            scalar.squeeze(1),
            *grams,
            *(parts[key] for key in sorted(parts)),
            quartic,
            snorm,
            anorm,
            code,
        )
