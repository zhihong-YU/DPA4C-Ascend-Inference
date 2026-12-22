"""Report the single-card runtime and fingerprint the project-specific interfaces."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import shutil
import sys
from pathlib import Path


def fingerprint():
    if not os.environ.get("ASCEND_HOME_PATH"):
        raise RuntimeError("Source the CANN set_env.sh before running the environment check")
    modules = {
        name: importlib.import_module(name)
        for name in ("torch", "torch_npu", "triton", "numpy", "ase", "deepmd", "flag_gems")
    }
    versions = {name: getattr(m, "__version__", "unversioned") for name, m in modules.items()}
    root = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    compilers = [os.environ.get("CXX", "g++"), "bisheng"]
    for c in compilers:
        if shutil.which(c) is None:
            raise RuntimeError(f"Compiler {c} is unavailable")
    importlib.import_module("triton.experimental.tle.language")
    checks = {
        "deepmd.kernels.cuda.dpa4c.graph_compress": (
            "descriptor_profile",
            "_cpu_descriptor",
            "coupling_records",
            "compressed_operator_arguments",
            "build_charge_state_artifacts",
        ),
        "deepmd.kernels.cuda.graph_fitting": ("fitting_operator_arguments",),
        "deepmd.pt_expt.utils.serialization": ("serialize_from_file",),
        "flag_gems.utils.libentry": ("libentry",),
        "flag_gems.utils.codegen_config_utils": ("get_codegen_config",),
    }
    sources = {}
    for name, attributes in checks.items():
        module = importlib.import_module(name)
        for attr in attributes:
            if not hasattr(module, attr):
                raise RuntimeError(f"Missing {name}.{attr}")
        sources[name] = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    npu = modules["torch"].npu
    if not npu.is_available():
        raise RuntimeError("No visible Ascend device")
    return dict(
        python=platform.python_version(),
        architecture=platform.machine(),
        device=npu.get_device_name(0),
        cann=root.name,
        packages=versions,
        source_sha256=sources,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, help="Save a new JSON fingerprint")
    p.add_argument("--check", action="store_true", help="Compare with docs/environment.json")
    args = p.parse_args()
    result = fingerprint()
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    print(text)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    if args.check:
        expected = json.loads(
            (Path(__file__).resolve().parents[1] / "docs" / "environment.json").read_text()
        )
        if expected != result:
            mismatches = [k for k in result if expected.get(k) != result[k]]
            print(
                f"Different from the measured environment: {', '.join(mismatches)}", file=sys.stderr
            )
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
