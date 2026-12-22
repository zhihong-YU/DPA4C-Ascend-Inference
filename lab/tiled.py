"""Complete neighbor aggregation in 32x32 blocks. Each unordered block pair is visited once."""

import torch
from dpa4c_ascend.pipeline import Pipeline, _lengths
from dpa4c_ascend.kernels.common import cores, opt
from dpa4c_ascend.kernels.compact import project
from dpa4c_ascend.kernels.radial import dpfx_raw_basis, dpfx_gate_tangent
from dpa4c_ascend.kernels.normalize import dpfx_norm_grad, dpfx_normalize
from dpa4c_ascend.kernels.geometry import dpfx_neighbors
from dpa4c_ascend.readout import FeatureBuffer
from .geometry import tile_neighbors
from .forces import tile_force_virial, small_force_virial
from .norm import tile_normalize
from .cross import compact_cross, operation

from .plans import orders_for


def reorder(x, index):
    if index is None:
        return x
    return x.reshape(-1, len(index), 32, *x.shape[1:]).index_select(1, index).reshape_as(x)


def reorder_derivatives(items, index):
    if index is None:
        return items
    out = []
    for i, v in enumerate(items):
        y = reorder(v, index)
        if i in (0, 1):
            y = y.permute(2, 1, 0).contiguous().permute(2, 1, 0)
        elif i == 3:
            y = y.movedim(0, -1).contiguous().movedim(-1, 0)
        else:
            y = y.contiguous()
        out.append(y)
    return tuple(out)


class TilePipeline(Pipeline):
    def __init__(self, params, n, variant="auto"):
        super().__init__(params)
        self.n = n
        self.pack = min(32, n)
        self.groups = max(1, n // 32)
        self.stack = variant == "stack"
        orders = orders_for(n, variant)
        self.checks = len(orders)
        self.orders = []
        for perm in orders:
            if perm == list(range(self.groups)):
                self.orders.append((None, None))
            else:
                order = torch.tensor(perm, dtype=torch.int64)
                self.orders.append(
                    (order.to(params.head.device), order.argsort().to(params.head.device))
                )
        if self.direct and self.checks > 1:
            operation()

    @torch.no_grad()
    def direct_cross(self, key, r, w, slope, s, z, d, count):
        freq, a, b = self.p.mlp
        m = count.numel()
        # Each source owns 16 candidate offsets before the live list is formed.
        # The two directed edges share their MLP value and tangent only.
        r, key, cuts, chunk = compact_cross(r, key, m)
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
    def _finish_tile(self, leaves, grads, tape, force, virial, cross):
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
            if self.pack == 8:
                small_force_virial[(cg,)](
                    v,
                    order,
                    bb,
                    xs,
                    ws,
                    force,
                    virial,
                    m,
                    slope,
                    start,
                    rows,
                    6.0,
                    self.p.eps**2,
                    self.pack,
                    **opt,
                )
            else:
                tile_force_virial[(cg,)](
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
                    self.pack,
                    cross,
                    **opt,
                )
            start += rows

    @torch.no_grad()
    def piece(self, x, types, alerts, cross):
        m, e = types.numel(), types.numel() * 32
        p = self.p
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
        args = (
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
        )
        if not cross and self.pack == 32:
            dpfx_neighbors[(cores,)](*args, **opt)
        else:
            tile_neighbors[(cores,)](*args, self.pack, cross, **opt)
        slope, ratio = slopes.chunk(2)
        basis = basis.view(m, 32, 16)
        d = x.new_empty(e, 128)
        z = x.new_empty(e, 16)
        s = x.new_empty(m, 128)
        mat = x.new_empty(m, 16, 16)
        if self.direct:
            fn = self.direct_cross if cross else self._direct
            fn(key, delta, w, slope, s, z, d, count)
        else:
            bins = p.coeff.size(0) * p.coeff.size(1)
            self.native(
                "spline", (p.coeff, key, delta, w, slope, s, z, d, count), m, bins, 16, cores
            )
        torch.bmm(basis.transpose(1, 2), z.view(m, 32, 16), out=mat)
        return s, mat, (v, order, d, z, w, slope, ratio, count, basis)

    def __call__(self, x, types, raw, force, virial, num, alerts):
        m = types.numel()
        if m % 2048 != 0 or m % self.n != 0 or alerts.numel() * 16 != m * self.checks:
            raise ValueError("Unexpected tile or alert size")
        with torch.no_grad():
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
            tapes = []
            weights = []
            for k, (perm, inv) in enumerate(self.orders):
                s, mat, tape = self.piece(
                    reorder(x.view(m, 3), perm),
                    reorder(types, perm),
                    alerts.view(self.checks, -1)[k],
                    k != 0,
                )
                tapes.append(tape)
                weights.append(reorder(tape[4].view(m, 32), inv))
                if not k:
                    S, A = s, mat
                    torch.sum(tape[7], dim=0, dtype=torch.int32, out=num)
                else:
                    S.add_(reorder(s, inv))
                    A.add_(reorder(mat, inv))
                    num.add_(torch.sum(tape[7], dtype=torch.int32))
            if self.stack:
                # Exact short-range certificate computed on every replay, including the timed ones.
                # Only adjacent 32-atom slabs are paired. Any contact with a more distant slab
                # must be excluded by its x bounds, otherwise this benchmark is invalid.
                pos = x[..., 0].reshape(-1, self.groups, 32).contiguous()
                left = pos.amin(-1)
                right = pos.amax(-1)
                ordered = (left[:, 1:] >= left[:, :-1]).all(1)
                separated = (left[:, 2:] - right[:, :-2] > 6.001).all(1)
                alerts[: len(x)].add_(torch.logical_not(ordered & separated).float())
            if self.checks == 1:
                dpfx_normalize[(self.gather_grid,)](
                    weights[0], S, A, *leaves[1:], self.forward_lut, m, scalar, 32, 0.25, **opt
                )
            else:
                all_w = torch.stack(weights)
                tile_normalize[(self.gather_grid,)](
                    all_w,
                    S,
                    A,
                    *leaves[1:],
                    self.forward_lut,
                    m,
                    scalar,
                    self.checks,
                    32,
                    0.25,
                    **opt,
                )
        with torch.enable_grad():
            leaves = tuple(v.detach().requires_grad_() for v in leaves)
            features = self.readout(leaves, types, buffer)
            grad = self._fit(features, raw)
            partials = torch.autograd.grad(features, leaves, grad)
        if self.n <= 32:
            self._finish_tile(leaves, partials, tapes[0], force, virial, False)
            return
        with torch.no_grad():
            vf = x.new_empty(m // 32, 9)
            tmp = x.new_empty(2, m, 3)
            for k, ((perm, inv), tape) in enumerate(zip(self.orders, tapes)):
                if k == 0:
                    self._finish(leaves, partials, tape, force, vf)
                    torch.sum(vf.view(-1, self.groups, 9), dim=1, out=virial)
                else:
                    self._finish_tile(
                        reorder_derivatives(leaves, perm),
                        reorder_derivatives(partials, perm),
                        tape,
                        tmp,
                        vf,
                        True,
                    )
                    force.view(m, 3).add_(reorder(tmp[0] - tmp[1], inv))
                    virial.add_(vf.view(-1, self.groups, 9).sum(1))
