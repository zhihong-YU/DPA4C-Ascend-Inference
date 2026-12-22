"""Segment a single finite crystal into disjoint center sets with full-frame edge gradients."""

import numpy as np
import torch
from dpa4c_ascend.pipeline import Pipeline
from dpa4c_ascend.kernels.common import cores, opt
from .lattice import SLOTS, MAX_MOVE, positions, segment
from .sparse import SparsePipeline
from .packed_ops import lattice_radii


class CrystalPipeline(SparsePipeline):
    grid = True

    def __init__(self, params, n, total, carbon, fast=False, transport=None):
        Pipeline.__init__(self, params)
        if params.ntypes != 1 or total * SLOTS >= 2**31 or n % 2048 or total % n:
            raise ValueError(
                "Expected a whole number of single-species crystals aligned to 2048 sites"
            )
        self.carbon = carbon
        self.frame_n = n
        self.n = 2048
        self.cap = SLOTS
        self.parts = self.cap // 32
        self.checks = 1
        self.fast = fast
        self.transport = transport
        self.ideal = positions(n) if transport is None else transport.slab.ideal()
        self.maps = []
        self.final_graphs = []
        if self.direct:
            from .bank import init_ops

            init_ops()
        else:
            table = params.coeff.reshape(-1, 512)
            assert table.size(0) == params.coeff.size(1)
            self.grid_table = torch.cat((table, table.new_zeros(1, 512)), dim=0)

    def allocate(self, g):
        if self.transport is None:
            g.outward = g.x.new_empty(g.atoms, self.cap, 3)
            g.gradient = g.outward
            g.source = g.x
        else:
            self.transport.allocate(g)
        g.local_virial = g.x.new_empty(g.atoms // 2048, 9)

    def partition(self, g, start, end, i):
        assert i == len(self.maps) and start < end
        n = self.frame_n
        a, b = start * 2048, end * 2048
        m = b - a
        if b > g.atoms:
            raise ValueError("Segment overrun")
        peer = np.empty(m * self.cap, dtype="i")
        reverse = np.empty_like(peer)
        upper = np.empty(m * self.cap, dtype="?")
        head = a
        while head < b:
            offset = head // n * n
            until = min(offset + n, b)
            sl = slice((head - a) * self.cap, (until - a) * self.cap)
            if self.transport is None:
                p, r, u = segment(n, head - offset, until - offset)
            else:
                p, r, u = self.transport.slab.maps(head - offset, until - offset)
            peer[sl] = p + offset
            reverse[sl] = r + offset * self.cap
            upper[sl] = u
            head = until

        # A bank contains 2,048 centers. Across banks, each endpoint builds its own
        # radius and tangent. Only a reverse partner in the same bank may be read.
        def device(arr):
            return torch.from_numpy(arr).to(g.device)

        if self.direct:
            own = np.arange(m * self.cap, dtype=np.int32)
            local = reverse - a * self.cap
            bank = SLOTS * 2048
            internal = np.where(local // bank == own // bank, local, own)
            assert internal.min() >= 0 and internal.max() < len(own)
            take = device(internal)
            share = device(upper.astype(np.int32))
        else:
            take = share = g.types[:1]
        ideal = device(self.ideal[np.arange(a, b) % n])
        meta = (a, b, device(peer), device(reverse), share, take, ideal)
        self.maps.append(meta)
        return (
            g.source,
            g.types[a:b],
            g.results[a:b].view(m, 1),
            g.outward[a:b],
            g.local_virial[start:end],
            g.results[g.atoms : g.offset].view(torch.int32)[i],
            g.results[g.offset + a // 16 : g.offset + b // 16],
            meta,
        )

    def __call__(self, x, types, raw, outward, virial, num, alerts, meta):
        a, b, peer, _, upper, internal, ideal = meta
        m = b - a
        with torch.no_grad():
            source = x.reshape(-1, 3)
            local = source[a:b]
            shifted = local - ideal
            good = (shifted.square().sum(1) < MAX_MOVE**2) & (types == self.carbon)
            torch.sum((~good).float().view(-1, 16), dim=1, out=alerts)
            xyz = local.T.contiguous()
            adjacent = torch.index_select(source, 0, peer)
            degree = peer.new_empty(m)
            radius = x.new_empty(m, self.cap) if self.direct else alerts
            lattice_radii[(cores,)](
                xyz,
                adjacent,
                upper,
                radius,
                degree,
                m,
                self.p.eps**2,
                self.direct,
                self.cap,
                8,
                8 * self.cap,
                **opt,
            )
            torch.sum(degree, dim=0, dtype=torch.int32, out=num)
        self.evaluate(
            local,
            types,
            raw,
            virial,
            None,
            xyz,
            degree,
            adjacent,
            degree,
            radius,
            internal,
            outward,
        )

    @torch.no_grad()
    def reduce(self, g, offset, streams):
        # Each output center belongs to just one worker. All source partitions
        # must have published their gradients before the reverse gathers begin.
        grad = g.gradient.reshape(-1, 3)
        force = g.force.reshape(-1, 3)
        for a, b, _, idx, _, _, _ in self.maps[offset::streams]:
            for left in range(a, b, 4096):
                right = min(left + 4096, b)
                rev = idx[(left - a) * self.cap : (right - a) * self.cap]
                part = g.outward[left:right]
                incoming = torch.index_select(grad, 0, rev).view_as(part)
                torch.sum(part - incoming, dim=1, out=force[left:right])
        if offset == 0:
            torch.sum(g.local_virial.view(g.frames, self.frame_n // 2048, 9), dim=1, out=g.virial)

    @torch.no_grad()
    def capture_final(self, g):
        if not self.fast:
            return
        groups = min(4, len(self.maps))
        for j in range(groups):
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                self.reduce(g, j, groups)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                self.reduce(g, j, groups)
            torch.npu.synchronize()
            self.final_graphs.append((stream, graph))
            if g.sample_memory()["free"] < g.guard * 2**30:
                raise MemoryError("No HBM margin for force graphs")

    @torch.no_grad()
    def finish(self, g):
        if not self.fast:
            self.reduce(g, 0, 1)
            return
        main = torch.npu.current_stream()
        for stream, graph in self.final_graphs:
            stream.wait_stream(main)
            with torch.npu.stream(stream):
                graph.replay()
        for stream, _ in self.final_graphs:
            main.wait_stream(stream)
