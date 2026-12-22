"""NPU graph lifetime, reusable per-stream scratch and synchronized energy readout."""

import threading
from contextlib import contextmanager

import torch
import torch_npu  # noqa: F401

from .dispatch import capture_ops
from .pipeline import Pipeline
from .weights import prepare

_CAPTURE = threading.RLock()


@contextmanager
def precision(hf32):
    """Keep capture-time precision changes local to the dedicated worker."""
    with _CAPTURE:
        previous = (
            torch.get_float32_matmul_precision(),
            torch.npu.matmul.allow_hf32,
            torch.npu.conv.allow_hf32,
        )
        try:
            torch.set_float32_matmul_precision("highest")
            torch.npu.matmul.allow_hf32 = hf32
            torch.npu.conv.allow_hf32 = False
            if torch.npu.matmul.allow_hf32 != hf32:
                raise RuntimeError("torch_npu did not accept the requested matrix precision")
            yield
        finally:
            torch.set_float32_matmul_precision(previous[0])
            torch.npu.matmul.allow_hf32 = previous[1]
            torch.npu.conv.allow_hf32 = previous[2]


def stream_sizes(capacity, compressed):
    if capacity == 6144:
        schedule = (13, 17, 17, 17, 17, 15) if compressed else (12, 15, 15, 15, 15, 12, 12)
        return tuple(n * 64 for n in schedule)
    if capacity in (64, 256, 1024):
        return (capacity,)
    raise ValueError("Unknown graph capacity")


class Graph:
    """Replay uses caller-provided validated tensors. Device outputs are borrowed until next call."""

    def __init__(self, art, active, hf32, coords, types):
        self.frames = len(coords)
        self.device = coords.device
        self.sizes = stream_sizes(self.frames, art.compressed)
        self.hf32 = hf32
        self.work = []
        with torch.npu.device(self.device), precision(hf32):
            self.params = prepare(art, active, hf32, self.device)
            self.pipeline = Pipeline(self.params)
            self.x = coords.clone()
            self.types = types.clone()
            self.force = torch.empty_like(coords)
            self.virial = coords.new_empty(self.frames, 9)
            self.atoms = self.frames * 32
            self.offset = self.atoms + len(self.sizes)
            self.results = coords.new_empty(self.offset + 2 * self.frames)
            self.pinned = torch.empty_like(self.results, device="cpu", pin_memory=True)
            self.host_force = torch.empty_like(self.force, device="cpu", pin_memory=True)
            self.host_virial = torch.empty_like(self.virial, device="cpu", pin_memory=True)
            self.scratch = torch.empty(self.atoms, 1, dtype=torch.float64, device="cpu")
            self.alerts = self.pinned[self.offset :].view(self.frames, 2)
            self._capture()

    def branch(self, i):
        start = sum(self.sizes[:i])
        end = start + self.sizes[i]
        atoms = slice(start * 32, end * 32)
        return (
            self.x[start:end],
            self.types[atoms],
            self.results[atoms].view(-1, 1),
            self.force[start:end],
            self.virial[start:end],
            self.results[self.atoms : self.offset].view(torch.int32)[i],
            self.results[self.offset + start * 2 : self.offset + end * 2],
        )

    def _capture(self):
        streams = [torch.npu.Stream() for _ in self.sizes]
        with capture_ops():
            torch.npu.synchronize()
            for i, stream in enumerate(streams):
                args = self.branch(i)
                with torch.npu.stream(stream):
                    for _ in range(3):
                        self.pipeline(*args)
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    self.pipeline(*args)
                torch.npu.synchronize()
                self.work.append((stream, graph))

    @torch.no_grad()
    def replay(self, x, types, bias, *, host_output=False):
        if (
            x.shape != self.x.shape
            or x.dtype != torch.float32
            or x.device != self.device
            or types.shape != self.types.shape
            or types.dtype != torch.int64
            or types.device != self.device
            or bias.shape != self.scratch.shape
            or bias.dtype != torch.float64
            or bias.device.type != "cpu"
        ):
            raise ValueError("Mismatched graph inputs")
        self.x.copy_(x, non_blocking=True)
        self.types.copy_(types, non_blocking=True)
        main = torch.npu.current_stream()
        for stream, graph in self.work:
            stream.wait_stream(main)
            with torch.npu.stream(stream):
                graph.replay()
        for stream, _ in self.work:
            main.wait_stream(stream)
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
        energy = self.scratch.view(self.frames, 32).sum(1)
        count = sum(self.pinned[self.atoms : self.offset].view(torch.int32).tolist())
        return {"energy": energy, "force": force, "virial": virial}, count
