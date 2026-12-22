"""Compact the full cutoff graph into directed neighbor rows. Use only with verified capacity."""

import torch
from dpa4c_ascend.pipeline import Pipeline, _lengths
from dpa4c_ascend.kernels.common import cores, opt
from dpa4c_ascend.kernels.normalize import dpfx_norm_grad
from dpa4c_ascend.readout import FeatureBuffer
from .packed_ops import packed_neighbors, packed_geom, packed_vjp
from .norm import tile_normalize


class SparsePipeline(Pipeline):
    grid = False

    def __init__(self, params, n, variant):
        super().__init__(params)
        self.n = n
        self.checks = 1
        self.rows = variant.startswith(("rows", "swap", "flat", "both"))
        self.fast = variant.startswith(("flat", "both"))
        self.swap = variant.startswith(("swap", "both"))
        self.cap = int(variant[4:] if self.rows else variant.removeprefix("packed"))
        if self.rows:
            if n < 128:
                raise ValueError("Rows require at least 128 centers")
            from .cross import operation

            operation("row_neighbors")
        if (
            n not in (64, 128, 256, 512, 1024)
            or self.cap not in (32, 64, 96, 128, 160, 192, 256)
            or self.cap > n
        ):
            raise ValueError("Check atom or neighbor capacity")
        self.parts = self.cap // 32
        if self.direct:
            from .bank import init_ops

            init_ops()

    def reverse(self, ranks, addr, peers, m):
        if not self.swap:
            return torch.index_select(ranks.view(-1), 0, addr.view(-1))
        from .packed_ops import swap_rows, reverse_lookup

        if m * self.cap > 2**24:
            raise ValueError("Reverse slots would exceed exact FP32 integers")
        trans = torch.empty_like(ranks)
        inv = torch.empty_like(addr.view(-1))
        swap_rows[(cores,)](ranks, trans, m, self.n, 64, **opt)
        reverse_lookup[(cores,)](trans, peers, inv, m, self.n, self.cap, 4, **opt)
        return inv

    def build_neighbors(self, xyz, ranks, addr, peers, degree, flags, radius, m, direct):
        slots = self.cap
        if self.rows:
            from .bank import enqueue
            from .packed_ops import prepare_radii

            enqueue(
                "row_neighbors", (xyz, ranks, addr, peers, degree, flags), m, self.n, slots, cores
            )
            if direct:
                prepare_radii[(cores,)](
                    xyz, peers, radius, m, self.n, slots, self.p.eps**2, 8, 8 * slots, **opt
                )
        else:
            packed_neighbors[(cores,)](
                xyz,
                ranks,
                addr,
                peers,
                degree,
                flags,
                radius,
                m,
                self.n,
                slots,
                self.n.bit_length() - 1,
                self.p.eps**2,
                direct,
                **opt,
            )

    @torch.no_grad()
    def finish_part(self, leaves, grads, tape, force, virial, k):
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
            packed_vjp[(cg,)](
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
                k,
                self.cap,
                self.fast,
                6.0,
                self.p.eps**2,
                512,
                **opt,
            )
            start += rows

    @torch.no_grad()
    def piece(self, x, xyz, active, addr, degree, k, bank, identity):
        m = active.numel()
        e = m * 32
        p = self.p
        v = x.new_empty(3, e)
        count = active.new_empty(m)
        basis = x.new_empty(e, 16)
        delta = x.new_empty(e)
        w = x.new_empty(e)
        slopes = x.new_empty(2 * e)
        key = active.new_empty(e)
        packed_geom[(cores,)](
            xyz,
            active,
            addr,
            degree,
            k,
            bank,
            p.ntypes,
            v,
            count,
            basis,
            delta,
            w,
            key,
            slopes,
            m,
            6.0,
            p.eps**2,
            p.step,
            p.coeff.size(1),
            self.n,
            self.cap,
            16,
            512,
            self.direct,
            self.grid,
            **opt,
        )
        slope, ratio = slopes.chunk(2)
        basis = basis.view(m, 32, 16)
        d = x.new_empty(e, 128)
        z = x.new_empty(e, 16)
        s = x.new_empty(m, 128)
        mat = x.new_empty(m, 16, 16)
        if not self.direct:
            bins = p.coeff.size(0) * p.coeff.size(1)
            table = self.grid_table if self.grid else p.coeff
            self.native(
                "spline",
                (table, key, delta, w, slope, s, z, d, count),
                m,
                bins + int(self.grid),
                16,
                cores,
            )
            torch.bmm(basis.transpose(1, 2), z.view(m, 32, 16), out=mat)
        return s, mat, (v, identity, d, z, w, slope, ratio, count, basis), key

    def __call__(self, x, types, raw, force, virial, num, alerts):
        m = types.numel()
        p = self.p
        slots = self.cap
        if m % 2048 or m % self.n or alerts.numel() != m // 16:
            raise ValueError("Invalid packed geometry")
        with torch.no_grad():
            xyz = x.view(-1, 3).T.contiguous()
            active = p.remap.index_select(0, types)
            ranks = active.new_empty((m, self.n))
            addr = active.new_empty((m, slots))
            peers = torch.empty_like(addr)
            degree = active.new_empty(m)
            flags = x.new_empty(m)
            radius = x.new_empty(m, slots) if self.direct else flags
            self.build_neighbors(xyz, ranks, addr, peers, degree, flags, radius, m, self.direct)
            torch.sum(flags.view(-1, 16), dim=1, out=alerts)
            torch.sum(degree, dim=0, dtype=torch.int32, out=num)
            inverse = self.reverse(ranks, addr, peers, m)
            del ranks, addr
        self.evaluate(
            x, types, raw, virial, force, xyz, active, peers, degree, radius, inverse, None
        )

    def evaluate(
        self, x, types, raw, virial, force, xyz, active, peers, degree, radius, inverse, output
    ):
        m = types.numel()
        slots = self.cap
        with torch.no_grad():
            identity = torch.arange(m * 32, dtype=torch.int32, device=x.device)
            if self.direct:
                from .bank import compact_pairs, project_bank

                bank, radii, limits = compact_pairs(radius, inverse, m, slots)
            else:
                bank = peers
            pieces = [
                self.piece(x, xyz, active, peers, degree, k, bank, identity)
                for k in range(self.parts)
            ]
            if self.direct:
                project_bank(self, radii, limits, pieces, m, slots)
            S, A = pieces[0][:2]
            for s, mat, _, _ in pieces[1:]:
                S.add_(s)
                A.add_(mat)
            weights = torch.stack([tape[4] for _, _, tape, _ in pieces])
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
            tile_normalize[(self.gather_grid,)](
                weights, S, A, *leaves[1:], self.forward_lut, m, scalar, self.parts, 32, 0.25, **opt
            )
        with torch.enable_grad():
            leaves = tuple(v.detach().requires_grad_() for v in leaves)
            features = self.readout(leaves, types, buffer)
            grad = self._fit(features, raw)
            partials = torch.autograd.grad(features, leaves, grad)
        with torch.no_grad():
            outward = x.new_empty(m, slots, 3) if output is None else output
            stress = x.new_empty(self.parts, m // 16, 9)
            for k, (_, _, tape, _) in enumerate(pieces):
                self.finish_part(leaves, partials, tape, outward, stress[k], k)
            torch.sum(stress.view(self.parts, -1, self.n // 16, 9), dim=(0, 2), out=virial)
            if output is None:
                inward = torch.index_select(outward.view(-1, 3), 0, inverse)
                torch.sum(outward - inward.view_as(outward), dim=1, out=force.view(m, 3))
