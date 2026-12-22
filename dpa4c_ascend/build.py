"""Build the Ascend C kernels and the torch_npu queue bridge on the target."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import platform
import shutil
import subprocess
import sysconfig
from pathlib import Path

SRC = Path(__file__).with_name("native")
SOC = "Ascend910_9382"
NAMES = ("angular", "adjoint", "spline", "pair", "compact", "queue")


def _module(name):
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.origin:
        raise RuntimeError(f"Missing Python package {name} in the active environment")
    return Path(spec.origin).resolve().parent


def _toolkit():
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home:
        raise RuntimeError("Source the CANN set_env.sh before building or running")
    root = Path(home).resolve()
    path = root / (platform.machine() + "-linux")
    if not (path / "include").is_dir():
        raise RuntimeError(f"Cannot find Ascend headers under {path}")
    return path


def cache_dir():
    import torch
    import torch_npu

    fingerprint = hashlib.sha256()
    for s in (
        SOC,
        _toolkit(),
        _module("torch"),
        _module("torch_npu"),
        torch.__version__,
        torch_npu.__version__,
        torch._C._GLIBCXX_USE_CXX11_ABI,
    ):
        fingerprint.update(str(s).encode())
    for src in [Path(__file__), *sorted(SRC.glob("*.asc")), *sorted(SRC.glob("*.cpp"))]:
        fingerprint.update(src.read_bytes())
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "dpa4c-ascend" / fingerprint.hexdigest()[:20]


def compile_kernel(name, destination):
    import torch

    dev = _toolkit()
    if name == "queue":
        pt, npu = _module("torch"), _module("torch_npu")
        headers = [
            pt / "include",
            pt / "include/torch/csrc/api/include",
            npu / "include",
            npu / "include/third_party/acl/inc",
            dev / "include",
            sysconfig.get_path("include"),
        ]
        libs = [pt / "lib", npu / "lib", dev / "lib64"]
        args = [
            os.environ.get("CXX", "g++"),
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
            SRC / "queue.cpp",
            "-o",
            destination,
            *[f"-I{p}" for p in headers],
            *[f"-L{p}" for p in libs],
            "-ltorch_npu",
            "-lc10",
            "-ltorch_cpu",
            "-ltorch",
            "-lascendcl",
            "-Wl,-rpath," + ":".join(map(str, libs)),
        ]
    else:
        args = [
            "bisheng",
            "-x",
            "asc",
            f"--npu-soc={SOC}",
            "-O2",
            "-std=c++17",
            "-fPIC",
            "-shared",
            SRC / (name + ".asc"),
            "-o",
            destination,
            f"-I{dev}/asc/include",
            f"-I{dev}/include",
            f"-L{dev}/lib64",
            "-lascendcl",
            "-lruntime",
        ]
    if not shutil.which(args[0]):
        raise RuntimeError(f"Missing compiler {args[0]}")
    subprocess.run(args, check=True)


def build(force=False):
    import fcntl

    out = cache_dir()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "compile.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in NAMES:
            final = out / (name + ".so")
            if final.is_file() and not force:
                continue
            print(f"Compiling {name}", flush=True)
            tmp = out / (name + f".{os.getpid()}.so")
            try:
                compile_kernel(name, tmp)
                tmp.replace(final)
            finally:
                tmp.unlink(missing_ok=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    print(build(ap.parse_args().force))
