"""Thin ABI for launching the Ascend C operators through the current torch_npu stream."""

import ctypes as c
from functools import lru_cache

import torch

from .build import build


class Native:
    def __init__(self):
        folder = build()
        self.queue = c.CDLL(str(folder / "queue.so")).dpa_queue
        signature = [c.c_void_p] * 10 + [c.c_uint32] * 4
        self.queue.argtypes = [c.c_char_p, c.c_void_p, *signature]
        self.queue.restype = c.c_int
        self.ops = {}
        for name in ("adjoint", "angular", "spline", "pair", "compact"):
            op = c.CDLL(str(folder / (name + ".so"))).dpa_launch
            op.argtypes = signature
            op.restype = None
            self.ops[name] = op

    def __call__(self, name, values, m, bins, mode, blocks):
        max_size = 2**20 if name == "compact" else 2**18
        if not (
            0 < m < max_size
            and 1 <= blocks <= 48
            and 0 < len(values) <= 9
            and all(
                t.is_contiguous()
                and t.device == values[0].device
                and t.device.type == "npu"
                and t.dtype in (torch.float32, torch.int32)
                for t in values
            )
        ):
            raise RuntimeError(f"Invalid {name} tensor layout or launch size")
        if name == "pair" and (m not in (128, 192) or not 1 <= mode <= 16 or bins != mode**2):
            raise ValueError("Unsupported pair table or radial tile")
        if name == "compact" and (
            bins not in (2048, 3072)
            or m % bins
            or [v.numel() for v in values] != [m, 2 * m, m, 2 * m, m // bins * 8]
        ):
            raise ValueError("Invalid compacted pair tile or storage")
        pointers = [t.data_ptr() for t in values]
        pointers.extend([pointers[-1]] * (9 - len(pointers)))
        stream = torch.npu.current_stream().npu_stream
        rc = self.queue(
            ("dpa_" + name).encode(), self.ops[name], stream, *pointers, m, bins, mode, blocks
        )
        if rc:
            raise RuntimeError(f"Could not enqueue {name} (code {rc})")


@lru_cache(maxsize=1)
def native():
    return Native()
