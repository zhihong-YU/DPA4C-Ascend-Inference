"""Device worker for inference. Each output is checked and no fallback is allowed."""

import time
import os
import torch
import torch_npu  # noqa: F401

from dpa4c_ascend import Predictor
from dpa4c_ascend.benchmark import output_digest, _outputs
from dpa4c_ascend.data import digest
from dpa4c_ascend.metrics import ARTIFACTS, sha256, PEAK_TFLOPS, INPUT_DIGEST, EDGES
from .cases import make, work, neighbors


class Trial:
    def __init__(
        self,
        rank,
        shard,
        fmt,
        prec,
        n,
        case,
        tiles,
        width=0,
        variant="auto",
        guard=3.0,
        partition=None,
    ):
        torch.npu.set_device(rank)
        from .graph import WorkGraph

        torch.set_num_threads(4)
        before, total = torch.npu.mem_get_info()
        if before < 58 * 2**30:
            raise RuntimeError(("card in use?", rank, before, total))
        p = Predictor(os.environ[fmt.upper()], prec, rank)
        assert sha256(p.path) == ARTIFACTS[fmt]
        assert torch.npu.get_device_name(rank) == "Ascend910_9382"
        if tiles * 2048 % n:
            raise ValueError("Incomplete final frame")
        frames = tiles * 2048 // n
        x, t, seed = make(case, n, frames, shard, p.elements)
        self.x, self.t = x, t
        self.n = n
        key = digest(x, t)
        neigh = neighbors(x)
        if (case, n, frames, shard) == ("molecule", 32, 6144, 0):
            assert key == INPUT_DIGEST and neigh["edges"] == EDGES
        self.p = p
        self.args = p._tensors(x, t)
        self.host = (x.pin_memory(), t.flatten().pin_memory(), self.args[-1])
        sizes = None if partition is None else [t * 2048 // n for t in partition]
        self.graph = WorkGraph(
            p, *self.args[:2], width=width, variant=variant, guard=guard, sizes=sizes
        )
        y, e = self.call()
        self.first = _outputs(y)
        self.signature = output_digest(self.first)
        if (self.graph.alerts > 0).any() or e != neigh["edges"]:
            raise RuntimeError(
                f"CPU {neigh['edges']} vs device {e} edges, alerts={self.graph.alerts.max().item()}"
            )
        self.edges = e
        flops = work(fmt, n, frames, e)
        self.info = dict(
            rank=rank,
            shard=shard,
            seed=seed,
            model=fmt,
            model_sha256=ARTIFACTS[fmt],
            precision=prec,
            case=case,
            n=n,
            frames=frames,
            tiles=tiles,
            atoms=n * frames,
            layout=[1] * frames if self.graph.grid else self.graph.sizes,
            graph_atoms=[a * (2048 if self.graph.grid else n) for a in self.graph.sizes],
            variant=variant,
            input_sha256=key,
            output_sha256=self.signature,
            **neigh,
            flops=flops,
            peak_tf=PEAK_TFLOPS[prec],
            free_before=before,
            total=total,
            capture_s=self.graph.capture_s,
            record=self.graph.memory,
            after=self.graph.sample_memory(),
            alert_count=int((self.graph.alerts > 0).sum().item()),
        )
        if self.graph.grid:
            assert sum(self.info["graph_atoms"]) == n * frames
        print(
            "READY",
            rank,
            fmt,
            prec,
            n,
            frames,
            len(self.graph.sizes),
            e,
            round(self.info["after"]["free"] / 2**30, 2),
            round(self.graph.capture_s, 2),
            flush=True,
        )

    def call(self, host=False):
        return self.graph.replay(*(self.host if host else self.args), host_output=host)

    def check(self, y, e):
        h = output_digest(_outputs(y))
        if h != self.signature or e != self.edges or (self.graph.alerts > 0).any():
            raise RuntimeError(("output drift", self.signature, h, self.edges, e))

    def run(self, window, warmup, steps, barrier=None, host=False, repeat=1, mode="sync"):
        self.graph.group = window or (6 if self.p.artifact.compressed else 7)
        for _ in range(warmup):
            y, e = self.call(host)
        self.check(y, e)
        stamps = []
        torch.npu.synchronize()
        for i in range(steps):
            if barrier and (mode == "sync" or i == 0):
                barrier.wait()
            t0 = time.perf_counter_ns()
            for _ in range(repeat):
                y, e = self.call(host)
            torch.npu.synchronize()
            t1 = time.perf_counter_ns()
            stamps.append((t0, t1))
        if barrier:
            barrier.wait()
        self.check(y, e)
        ms = sum((b - a) for a, b in stamps) / steps / 1e6 / repeat
        mfu = self.info["flops"] * 100 / (ms * 1e9 * self.info["peak_tf"])
        return dict(
            window=self.graph.group,
            host=host,
            repeat=repeat,
            mode=mode,
            warmup=warmup,
            steps=steps,
            stamps=stamps,
            ms=ms,
            mfu=mfu,
            memory=self.graph.sample_memory(),
        )
