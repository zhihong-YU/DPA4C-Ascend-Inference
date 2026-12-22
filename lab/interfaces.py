"""Two passes for molecular stacks. The second covers both adjacent molecules."""

import torch
import triton
import triton.language as tl
from flag_gems.utils import libentry
from dpa4c_ascend.kernels.common import cores, opt
from dpa4c_ascend.readout import FeatureBuffer
from .tiled import TilePipeline
from .sparse import SparsePipeline
from .norm import tile_normalize
from .bank import compact_pairs, project_bank


@libentry(cache_binding=True)
@triton.jit
def join_neighbors(
    XYZ,
    REV,
    ADDR,
    PEERS,
    DEG,
    FLAGS,
    RADIUS,
    M,
    N: tl.constexpr,
    DIRECT: tl.constexpr,
    EPS: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
):
    # Check all 64 candidates for each row. The compacted matrix needs just
    # one 32-column pass when fewer than 32 adjacent-slab contacts exist.
    lane = tl.arange(0, 64)
    slot = tl.arange(0, T)
    rr = tl.arange(0, R)
    for p in range(tl.program_id(0), M // R, tl.num_programs(0)):
        origin = (p * R // N) * N
        block = (p * R % N) // 32
        prev = (block + N // 32 - 1) % (N // 32)
        nxt = (block + 1) % (N // 32)
        pos = tl.where(lane < 32, prev * 32, nxt * 32) + lane % 32
        center = p * R + rr
        x = tl.load(XYZ + origin + pos)
        y = tl.load(XYZ + M + origin + pos)
        z = tl.load(XYZ + 2 * M + origin + pos)
        a = x[None, :] - tl.load(XYZ + center)[:, None]
        b = y[None, :] - tl.load(XYZ + M + center)[:, None]
        c = z[None, :] - tl.load(XYZ + 2 * M + center)[:, None]
        d = a * a + b * b + c * c
        hit = tl.where(d < 36.0, 1.0, 0.0)
        pref = tl.trans(tl.cumsum(tl.trans(hit), 0))
        count = tl.sum(hit, 1).to(tl.int32)
        bad = tl.sum(tl.where(d < 0.25, 1.0, 0.0), 1)
        tl.store(FLAGS + center, bad + tl.where(count >= 32, 1.0, 0.0))
        tl.store(DEG + center, tl.minimum(count, 31))
        rank = tl.where(hit > 0.0, tl.minimum(pref.to(tl.int32) - 1, 31), 31)
        tl.store(REV + center[:, None] * 64 + lane[None, :], center[:, None] * 32 + rank)
        src = slot // 32
        j = slot % 32
        probe = tl.full((T,), 0, tl.int32)
        flat = tl.reshape(pref, (R * 64,))
        for k in tl.static_range(6):
            candidate = probe + (32 >> k)
            val = tl.gather(flat, src * 64 + candidate - 1, axis=0)
            probe = tl.where(val <= j.to(tl.float32), candidate, probe)
        valid = j < tl.gather(flat, src * 64 + 63, axis=0)
        right = probe >= 32
        other = tl.where(right, nxt * 32, prev * 32) + probe % 32
        here = (p * R % N) + src
        take = tl.where(valid, other, here)
        tl.store(PEERS + p * T + slot, take)
        # Every invalid slot points to one known zero derivative.
        address = (origin + other) * 64 + tl.where(right, 0, 32) + here % 32
        tl.store(ADDR + p * T + slot, tl.where(valid, address, M * 64))
        if DIRECT:
            dist = tl.gather(tl.reshape(d, (R * 64,)), src * 64 + probe, axis=0)
            tl.store(RADIUS + p * T + slot, tl.where(take > here, tl.sqrt(dist + EPS), 0.0))


class InterfacePipeline(SparsePipeline):
    def __init__(self, params, n):
        if n not in (128, 256, 512, 1024):
            raise ValueError("At least four 32-site slabs required")
        super().__init__(params, n, "packed32")
        self.fast = True
        self.checks = 2
        self.pack = 32

    def __call__(self, x, types, raw, force, virial, num, alerts):
        n = self.n
        groups = n // 32
        m = types.numel()
        if m % 2048 or m % n or alerts.numel() != m // 8:
            raise ValueError("Invalid partition")
        with torch.no_grad():
            own, adj = alerts.chunk(2)
            s, mat, tape = TilePipeline.piece(self, x.view(m, 3), types, own, False)
            xyz = x.reshape(m, 3).T.contiguous()
            active = self.p.remap.index_select(0, types)
            ranks = active.new_empty(m * 64 + 8)
            ranks[-8:].fill_(31)
            addr = active.new_empty(m * 32)
            peers = active.new_empty(m, 32)
            degree = active.new_empty(m)
            flags = x.new_empty(m)
            radius = x.new_empty(m, 32) if self.direct else flags
            join_neighbors[(cores,)](
                xyz,
                ranks,
                addr,
                peers,
                degree,
                flags,
                radius,
                m,
                n,
                self.direct,
                self.p.eps**2,
                8,
                256,
                **opt,
            )
            torch.sum(degree + tape[7], dim=0, dtype=torch.int32, out=num)
            torch.sum(flags.view(-1, 16), dim=1, out=adj)
            pos = xyz[0].view(-1, groups, 32)
            left = pos.amin(-1)
            right = pos.amax(-1)
            good = (left[:, 1:] >= left[:, :-1]).all(1) & (left[:, 2:] - right[:, :-2] > 6.001).all(
                1
            )
            adj[: len(x)].add_((~good).float())
            inverse = torch.index_select(ranks, 0, addr)
            del ranks, addr
            identity = torch.arange(m * 32, device=x.device, dtype=torch.int32)
            if self.direct:
                bank, radii, limits = compact_pairs(radius, inverse, m, 32)
            else:
                bank = peers
            part = self.piece(x, xyz, active, peers, degree, 0, bank, identity)
            if self.direct:
                project_bank(self, radii, limits, [part], m, 32)
            ext, extra, second, _ = part
            s.add_(ext)
            mat.add_(extra)
            weights = torch.stack([tape[4], second[4]])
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
                weights, s, mat, *leaves[1:], self.forward_lut, m, scalar, 2, 32, 0.25, **opt
            )
        with torch.enable_grad():
            leaves = tuple(v.detach().requires_grad_() for v in leaves)
            features = self.readout(leaves, types, buffer)
            grad = self._fit(features, raw)
            partials = torch.autograd.grad(features, leaves, grad)
        with torch.no_grad():
            vf = x.new_empty(m // 32, 9)
            self._finish(leaves, partials, tape, force, vf)
            out = x.new_empty(m, 32, 3)
            stress = x.new_empty(m // 16, 9)
            self.finish_part(leaves, partials, second, out, stress, 0)
            inbound = torch.index_select(out.view(-1, 3), 0, inverse)
            force.reshape(m, 3).add_(torch.sum(out - inbound.view_as(out), 1))
            torch.sum(vf.view(-1, groups, 9), dim=1, out=virial)
            virial.add_(stress.view(-1, n // 16, 9).sum(1))
