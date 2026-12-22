"""Verify the installed DeePMD-kit sources and the native CUDA files against a pinned checkout."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(checkout, installed, proof):
    origin = Path(checkout).resolve()
    hashes = {}
    for file in sorted(installed.rglob("*.py")):
        name = "deepmd/" + file.relative_to(installed).as_posix()
        if name in proof["generated"]:
            continue
        target = origin / name
        if not target.is_file() or file.read_bytes() != target.read_bytes():
            raise ValueError(f"DeePMD source mismatch in {name}")
        hashes[name] = digest(file)
    if (
        hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        != proof["matched_digest"]
    ):
        raise ValueError("Installed modules differ from the reference 3.2.0 environment")
    for name, expected in proof["loaded"].items():
        if name not in proof["generated"] and hashes.get(name) != expected:
            raise ValueError(f"Imported module differs from the benchmark: {name}")
    cuda = {}
    for line in (ROOT / "scripts/cuda-sources.sha256").read_text().splitlines():
        expected, filename = line.split()
        key = "source/op/pt/" + filename
        cuda[key] = digest(origin / key)
        if cuda[key] != expected:
            raise ValueError(f"CUDA source mismatch in {key}")
    if cuda != proof["cuda"]:
        raise ValueError("CUDA manifest changed")
    if digest(origin / "source/op/pt/CMakeLists.txt") != proof["cuda_build_rules_sha256"]:
        raise ValueError("CUDA build rules changed")
    return len(hashes), len(cuda)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    args = p.parse_args()
    proof = json.loads((ROOT / "benchmarks/evidence/upstream.json").read_text())
    if (args.checkout / ".git").exists():
        actual = subprocess.check_output(
            ["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True
        ).strip()
        if actual != proof["commit"]:
            raise ValueError(f"Use DeePMD commit {proof['commit']}")
    pkg = importlib.util.find_spec("deepmd")
    if pkg is None or pkg.origin is None:
        raise RuntimeError("Install DeePMD-kit in the active Python environment")
    py, cuda = verify(args.checkout, Path(pkg.origin).resolve().parent, proof)
    print(f"Verified {py} Python files and {cuda} CUDA sources against {proof['commit']}")
    print("Build-generated files outside the comparison:", ", ".join(proof["generated"]))


if __name__ == "__main__":
    main()
