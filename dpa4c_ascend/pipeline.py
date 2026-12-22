"""Capture one stream of complete 32-atom frames, including the force and virial."""

import torch

from .bridge import native
from .kernels.common import cores, opt
from .kernels.compact import compact, project
from .kernels.fitting import dpfx_bias, dpfx_hidden_grad, dpfx_last, dpfx_residual, dpfx_silu
from .kernels.forces import dpfx_force_virial
from .kernels.geometry import dpfx_neighbors, pair_table
from .kernels.normalize import dpfx_norm_grad, dpfx_normalize
from .kernels.radial import dpfx_gate_tangent, dpfx_raw_basis
from .readout import FeatureBuffer, Readout


def _lengths(size, alignment, parts):
    parts = min(parts, size // alignment)
    q, rem = divmod(size // alignment, parts)
    if not q or size % alignment:
        raise ValueError("Incomplete frame tile")
    return [alignment * (q + int(i < rem)) for i in range(parts)]


def _tables(device):
    # Rows of 16 angular components and 16 channels. Skip structurally zero cells.
    ids = torch.arange(32 * 256, dtype=torch.int32).view(32, 16, 16)
    forward = torch.cat(
        [
            ids[:, 1:4].permute(2, 1, 0).flatten(),
            ids[:, 4:9, :8].flatten(),
            ids[:, 9:, 0].T.flatten(),
        ]
    ).contiguous()
    r = 32
    inv = torch.full((r, 16, 16), r * 95, dtype=torch.int32)
    inv[:, 1:4] = torch.arange(r * 48, dtype=torch.int32).view(r, 16, 3).transpose(1, 2)
    inv[:, 4:9, :8] = r * 48 + torch.arange(r * 40, dtype=torch.int32).view(r, 5, 8)
    inv[:, 9:, 0] = r * 88 + torch.arange(r * 7, dtype=torch.int32).view(r, 7)
    return forward.to(device), inv.to(device)


class Pipeline:
    def __init__(self, params):
        self.p = params
        self.readout = Readout(params)
        self.native = native()
        self.forward_lut, self.inverse_lut = _tables(params.head.device)
        self.pairs = pair_table(params.head.device)
        self.direct = params.mlp is not None
        self.w0_t = params.layers[0][0] if params.hf32 else params.layers[0][0].T.contiguous().T
        self.fit_parts = 6
        self.fit_grid = cores if self.direct else (40 if params.hf32 else 36)
        self.gather_grid = cores if self.direct else 40

    @torch.no_grad()
    def _direct(self, key, r, w, slope, s, z, d, count):
        freq, a, b = self.p.mlp
        m = count.numel()
        # Each source owns 16 candidate offsets before the live list is formed.
        # The two directed edges share their MLP value and tangent only.
        r, key, cuts, chunk = compact(r, key, m)
        basis = r.new_empty(2 * chunk * 16, 16)
        pre = r.new_empty(2 * chunk * 16, 768)
        # The gate writes columns 0..343. Zero the remaining aligned columns once per stream.
        act = r.new_zeros((2 * chunk * 16, 384))
        radial = r.new_empty(2 * chunk * 16, 160)
        for start in range(0, m, chunk):
            end = min(start + chunk, m)
            edges = slice(32 * start, 32 * end)
            n = (end - start) * 16
            limit = cuts[start // chunk :]
            dpfx_raw_basis[(24,)](
                r[16 * start : 16 * end], freq, basis, n, 128, self.p.hf32, limit, **opt
            )
            project(basis, a, pre, limit)
            dpfx_gate_tangent[(32,)](pre, act, n, 384, 8, self.p.hf32, limit, **opt)
            project(act, b, radial, limit)
            self.native(
                "pair",
                (
                    self.p.coeff,
                    key[edges],
                    radial[: 2 * n],
                    w[edges],
                    slope[edges],
                    s[start:end],
                    z[edges],
                    d[edges],
                    count[start:end],
                ),
                end - start,
                self.p.coeff.size(0),
                self.p.ntypes,
                24,
            )

    @torch.no_grad()
    def _fit(self, x, target):
        m = x.size(0)
        (w0, b0), (w1, b1), (w2, b2) = self.p.layers
        wt1, wt2 = self.p.adjoints
        head = self.p.head
        hf = self.p.hf32
        sizes = _lengths(m, 2048, self.fit_parts)
        buffers = [x.new_empty(max(sizes), 384) for _ in range(4)]
        a = x @ w0
        du = torch.empty_like(a)
        activation, rb, cb = (
            (dpfx_silu, 32, 128) if not hf and not self.direct else (dpfx_bias, 16, 384)
        )
        start = 0
        for rows in sizes:
            sl = slice(start, start + rows)
            start += rows
            h, d0, d1, tmp = [v[:rows] for v in buffers]
            activation[(self.fit_grid,)](a[sl], b0, a[sl], h, d0, rows, 384, rb, cb, False, **opt)
            torch.mm(h, w1, out=tmp)
            activation[(self.fit_grid,)](tmp, b1, h, tmp, d1, rows, 384, rb, cb, True, **opt)
            torch.mm(tmp, w2, out=h)
            # Recycle hidden activations as soon as the reverse path can consume them.
            dpfx_last[(self.fit_grid,)](h, b2, tmp, head, target[sl], h, rows, 384, 16, hf, **opt)
            torch.mm(h, wt2.T, out=tmp)
            dpfx_hidden_grad[(self.fit_grid,)](tmp, head, d1, h, tmp, rows, 16, 384, hf, **opt)
            torch.mm(h, wt1.T, out=d1)
            dpfx_residual[(self.fit_grid,)](d1, tmp, head, d0, du[sl], tmp, rows, 384, 16, 0, **opt)
        return (self.w0_t @ du.T).T

    @torch.no_grad()
    def _finish(self, leaves, grads, tape, force, virial):
        v, order, d, z, w, slope, ratio, count, basis = tape
        m = count.numel()
        lengths = _lengths(m, 256, max(1, m // 2048))
        capacity = max(lengths)
        gs, ga, gb, gf, gsn, gan = grads
        normalized = (
            gs,
            ga.permute(2, 1, 0).contiguous().permute(2, 1, 0),
            gb.contiguous(),
            gf.movedim(0, -1).contiguous().movedim(-1, 0),
            gsn.contiguous(),
            gan.contiguous(),
        )
        dx = w.new_empty(capacity * 32)
        dw = torch.empty_like(dx)
        ds = w.new_empty(capacity, 128)
        da = w.new_empty(capacity, 16, 16)
        dz = w.new_empty(capacity, 32, 16)
        db = torch.empty_like(dz)
        start = 0
        ag, pg, vg, cg = (12, 32, 32, 28)
        for rows in lengths:
            sl = slice(start, start + rows)
            edges = slice(32 * start, 32 * (start + rows))
            local = [q[sl] for q in (*leaves, *normalized)]
            xs, ws = dx[: 32 * rows], dw[: 32 * rows]
            ss, aa, zz, bb = ds[:rows], da[:rows], dz[:rows], db[:rows]
            dpfx_norm_grad[(pg,)](
                w[edges], ss, aa, *local, ws, self.inverse_lut, rows, m, 32, 0.25, **opt
            )
            angular = z[edges].view(rows, 32, 16)
            self.native(
                "angular", (basis[sl], aa, zz, angular, bb), rows, 0, 2 if self.p.hf32 else 0, ag
            )
            self.native(
                "adjoint",
                (d[edges], angular, w[edges], ratio[edges], ss, zz, xs, count[sl]),
                rows,
                0,
                0,
                vg,
            )
            dpfx_force_virial[(cg,)](
                v,
                order,
                bb,
                xs,
                ws,
                force,
                virial,
                m // 32,
                slope,
                start // 32,
                rows // 32,
                6.0,
                self.p.eps**2,
                32,
                1024,
                **opt,
            )
            start += rows

    def __call__(self, x, types, raw, force, virial, num, alerts):
        m = types.numel()
        e = m * 32
        p = self.p
        with torch.no_grad():
            xyz = x.view(-1, 3).T.contiguous().view(3, -1, 32)
            active = p.remap.index_select(0, types).view(-1, 32)
            v = x.new_empty(3, e)
            order = active.new_empty(e)
            count = active.new_empty(m)
            basis = x.new_empty(e, 16)
            delta = x.new_empty(e // 2 if self.direct else e)
            w = x.new_empty(e)
            slopes = x.new_empty(2 * e)
            key = active.new_empty(e)
            dpfx_neighbors[(cores,)](
                xyz,
                active,
                p.ntypes,
                v,
                order,
                count,
                basis,
                delta,
                w,
                key,
                slopes,
                self.pairs,
                alerts,
                m,
                6.0,
                p.eps**2,
                p.step,
                p.coeff.size(1),
                32,
                16,
                512,
                5,
                self.direct,
                **opt,
            )
            slope, ratio = slopes.chunk(2)
            basis = basis.view(m, 32, 16)
            buffer = FeatureBuffer(x, m)
            scalar = buffer.x[:128]
            leaves = (
                scalar.T.view(m, 1, 128),
                x.new_empty(16, 3, m).permute(2, 1, 0),
                x.new_empty(m, 5, 8),
                x.new_empty(7, 1, m).movedim(-1, 0),
                x.new_empty(m, 1),
                x.new_empty(m, 1),
            )
            d = x.new_empty(e, 128)
            z = x.new_empty(e, 16)
            s = x.new_empty(m, 128)
            mat = x.new_empty(m, 16, 16)
            if self.direct:
                self._direct(key, delta, w, slope, s, z, d, count)
            else:
                bins = p.coeff.size(0) * p.coeff.size(1)
                self.native(
                    "spline", (p.coeff, key, delta, w, slope, s, z, d, count), m, bins, 16, cores
                )
            torch.bmm(basis.transpose(1, 2), z.view(m, 32, 16), out=mat)
            dpfx_normalize[(self.gather_grid,)](
                w, s, mat, *leaves[1:], self.forward_lut, m, scalar, 32, 0.25, **opt
            )
        # Only readout invariants require eager differentiation, and only at capture time.
        with torch.enable_grad():
            leaves = tuple(q.detach().requires_grad_() for q in leaves)
            features = self.readout(leaves, types, buffer)
            grad = self._fit(features, raw)
            partials = torch.autograd.grad(features, leaves, grad)
        self._finish(
            leaves, partials, (v, order, d, z, w, slope, ratio, count, basis), force, virial
        )
        torch.sum(count, dim=0, dtype=torch.int32, out=num)
