"""Full EFV, one graph per work partition, with frame boundaries preserved."""

import time
import torch
import torch_npu  # noqa: F401
from dpa4c_ascend.graph import precision, stream_sizes, capture_ops
from dpa4c_ascend.pipeline import Pipeline
from dpa4c_ascend.weights import prepare
from .plans import alert_range


def layout(tiles, n, compressed, size=0):
    # A tile counts 2,048 real atoms, not padded neighbor slots.
    if 2048 % n or tiles < 1:
        raise ValueError((tiles, n))
    if size:
        count, tail = divmod(tiles, size)
        rows = [size] * count + ([tail] if tail else [])
    else:
        period = [a // 64 for a in stream_sizes(6144, compressed)]
        full, tail = divmod(tiles, sum(period))
        rows = period * full
        for part in period:
            if tail <= 0:
                break
            if tail <= part + 2:
                rows.append(tail)
                break
            rows.append(part)
            tail -= part
    assert sum(rows) == tiles and max(rows) <= 31
    return [x * 2048 // n for x in rows]


class WorkGraph:
    def __init__(
        self, p, x, t, width=0, window=0, variant="auto", guard=3.0, sizes=None, transport=None
    ):
        self.device = p.device
        self.n = x.shape[1]
        self.frames = len(x)
        self.atoms = x.numel() // 3
        self.grid = variant in ("lattice", "latticeflat")
        self.transport = transport
        if transport is not None and (
            not self.grid or self.frames != 1 or self.n != transport.slab.atoms
        ):
            raise ValueError("Domain transport requires one correctly sized crystal per rank")
        alignment = 2048 if self.grid else self.n
        self.sizes = (
            layout(self.atoms // 2048, alignment, p.artifact.compressed, width)
            if sizes is None
            else sizes
        )
        if any(s <= 0 or s * alignment % 2048 or s * alignment >= 65536 for s in self.sizes):
            raise ValueError("Part sizes must contain 1 to 31 complete 2048-atom tiles")
        assert sum(self.sizes) * alignment == self.atoms
        self.group = window or (6 if p.artifact.compressed else 7)
        self.count = len(self.sizes)
        self.work = []
        self.memory = []
        self.t0 = time.perf_counter()
        self.guard = guard
        with torch.npu.device(self.device), precision(p.hf32):
            active = sorted(torch.unique(t.cpu()).tolist())
            self.params = prepare(p.artifact, active, p.hf32, self.device)
            if self.grid:
                from .crystal import CrystalPipeline

                self.pipeline = CrystalPipeline(
                    self.params,
                    self.n,
                    self.atoms,
                    p.elements.index("C"),
                    variant.endswith("flat"),
                    transport,
                )
                self.checks = self.pipeline.checks
            elif variant == "interfaces":
                from .interfaces import InterfacePipeline

                self.pipeline = InterfacePipeline(self.params, self.n)
                self.checks = self.pipeline.checks
            elif variant.startswith(("packed", "rows", "swap", "flat", "both")):
                from .sparse import SparsePipeline

                self.pipeline = SparsePipeline(self.params, self.n, variant)
                self.checks = self.pipeline.checks
            elif self.n == 32 and variant in ("auto", "stock"):
                self.pipeline = Pipeline(self.params)
                self.checks = 1
            else:
                from .tiled import TilePipeline

                self.pipeline = TilePipeline(self.params, self.n, variant)
                self.checks = self.pipeline.checks
            self.x = x.clone()
            self.types = t.clone()
            self.force = torch.empty_like(x)
            self.virial = x.new_empty(self.frames, 9)
            self.offset = self.atoms + self.count
            self.results = x.new_empty(self.offset + self.checks * self.atoms // 16)
            self.pinned = torch.empty_like(self.results, device="cpu", pin_memory=True)
            self.host_force = torch.empty_like(self.force, device="cpu", pin_memory=True)
            self.host_virial = torch.empty_like(self.virial, device="cpu", pin_memory=True)
            self.scratch = torch.empty(self.atoms, 1, dtype=torch.float64, device="cpu")
            self.alerts = self.pinned[self.offset :]
            if self.grid:
                self.pipeline.allocate(self)
            self.capture()

    def branch(self, start, end, i):
        if self.grid:
            return self.pipeline.partition(self, start, end, i)
        sl = slice(start * self.n, end * self.n)
        a, b = alert_range(start, end, self.n, self.checks)
        return (
            self.x[start:end],
            self.types[sl],
            self.results[sl].view(-1, 1),
            self.force[start:end],
            self.virial[start:end],
            self.results[self.atoms : self.offset].view(torch.int32)[i],
            self.results[self.offset + a : self.offset + b],
        )

    def sample_memory(self):
        free, total = torch.npu.mem_get_info()
        return dict(
            free=free,
            total=total,
            allocated=torch.npu.memory_allocated(),
            reserved=torch.npu.memory_reserved(),
            peak_reserved=torch.npu.max_memory_reserved(),
            peak_allocated=torch.npu.max_memory_allocated(),
            at=time.time_ns(),
        )

    def capture(self):
        start = 0
        with capture_ops():
            torch.npu.synchronize()
            self.memory.append(self.sample_memory())
            seen = set()
            for i, f in enumerate(self.sizes):
                free = self.memory[-1]["free"]
                if i > 0:
                    # Keep headroom for device-only allocations even with a fragmented pool.
                    expected = (self.memory[0]["free"] - free) * f / start
                    if free - expected < self.guard * 2**30:
                        raise MemoryError(
                            f"HBM guard at partition {i}/{len(self.sizes)}, {free / 2**30:.2f} GiB left"
                        )
                args = self.branch(start, start + f, i)
                stream = torch.npu.Stream()
                with torch.npu.stream(stream):
                    for _ in range(3 if f not in seen else 1):
                        self.pipeline(*args)
                torch.npu.synchronize()
                seen.add(f)
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    self.pipeline(*args)
                torch.npu.synchronize()
                self.work.append((stream, graph))
                self.memory.append(self.sample_memory())
                start += f
                if self.memory[-1]["free"] < self.guard * 2**30:
                    raise MemoryError("HBM margin breached")
        if self.grid:
            self.pipeline.capture_final(self)
        self.capture_s = time.perf_counter() - self.t0

    @torch.no_grad()
    def replay(self, x, t, bias, host_output=False):
        self.x.copy_(x, non_blocking=True)
        self.types.copy_(t, non_blocking=True)
        main = torch.npu.current_stream()
        if self.transport is not None:
            self.transport.coordinates(self)
        for i in range(0, len(self.work), self.group):
            waves = self.work[i : i + self.group]
            for stream, g in waves:
                stream.wait_stream(main)
                with torch.npu.stream(stream):
                    g.replay()
            for stream, _ in waves:
                main.wait_stream(stream)
        if self.transport is not None:
            self.transport.derivatives(self)
        if self.grid:
            self.pipeline.finish(self)
        self.pinned.copy_(self.results, non_blocking=True)
        force, virial = self.force, self.virial
        if host_output:
            force = self.host_force.copy_(force, non_blocking=True)
            virial = self.host_virial.copy_(virial, non_blocking=True)
        main.synchronize()
        self.scratch.copy_(self.pinned[: self.atoms].view(-1, 1))
        if self.params.head_bias is not None:
            self.scratch.add_(self.params.head_bias)
        self.scratch.add_(bias)
        energy = self.scratch.view(self.frames, self.n).sum(1)
        edges = sum(self.pinned[self.atoms : self.offset].view(torch.int32).tolist())
        return {"energy": energy, "force": force, "virial": virial}, edges
