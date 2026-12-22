"""Canonical cross-tile pair compaction. Reuse the unchanged native queue ABI."""

import ctypes as c
import fcntl
import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import torch
from dpa4c_ascend.build import _toolkit, SOC, cache_dir
from dpa4c_ascend.bridge import native


def build_cross(name="cross"):
    if name not in {"cross", "bank_scan", "bank_pair", "row_neighbors"}:
        raise ValueError("Unknown kernel")
    path = Path(__file__).with_name(name + ".asc")
    folder = cache_dir() / (name + "-" + hashlib.sha256(path.read_bytes()).hexdigest()[:16])
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / (name + ".so")
    with (folder / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not out.exists():
            dev = _toolkit()
            tmp = folder / f"cross.{os.getpid()}.so"
            subprocess.run(
                [
                    "bisheng",
                    "-x",
                    "asc",
                    f"--npu-soc={SOC}",
                    "-O2",
                    "-std=c++17",
                    "-fPIC",
                    "-shared",
                    path,
                    "-o",
                    tmp,
                    f"-I{dev}/asc/include",
                    f"-I{dev}/include",
                    f"-L{dev}/lib64",
                    "-lascendcl",
                    "-lruntime",
                ],
                check=True,
            )
            tmp.replace(out)
    return out


@lru_cache(maxsize=4)
def operation(name="cross"):
    lib = c.CDLL(str(build_cross(name)))
    kernel = lib.dpa_launch
    kernel.argtypes = [c.c_void_p] * 10 + [c.c_uint32] * 4
    kernel.restype = None
    return kernel


def compact_cross(r, key, m):
    chunk = 192 if m % 192 == 0 else 128
    e, t = m * 16, chunk * 16
    if not (
        0 < e < 2**20
        and e % t == 0
        and r.numel() == e
        and key.numel() == 2 * e
        and r.is_contiguous()
        and key.is_contiguous()
        and r.device.type == "npu"
        and key.device == r.device
        and r.dtype == torch.float32
        and key.dtype == torch.int32
    ):
        raise ValueError("Invalid unordered cross-pair arrays")
    radii, keys = torch.empty_like(r), torch.empty_like(key)
    counts = key.new_empty(e // t, 8)
    ptrs = [a.data_ptr() for a in (r, key, radii, keys, counts, counts, counts, counts, counts)]
    rc = native().queue(
        b"dpa_cross_compact",
        operation(),
        torch.npu.current_stream().npu_stream,
        *ptrs,
        e,
        t,
        0,
        min(24, e // t),
    )
    if rc:
        raise RuntimeError(f"Cross-pair queue error {rc}")
    return radii, keys, counts[:, 0], chunk


if __name__ == "__main__":
    print(build_cross())
