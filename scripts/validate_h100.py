"""Compare saved predictions to a shared CPU reference for exactly the standard frames."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dpa4c_ascend.data import write_arrays
from dpa4c_ascend.metrics import ARTIFACTS, INPUT_DIGEST, errors
from dpa4c_ascend.route import FORMAT

SHAPES = {"energy": (6144,), "force": (6144, 32, 3), "virial": (6144, 3, 3)}


def values(data):
    return {k: data[k].reshape(shape) for k, shape in SHAPES.items()}


def digest(y):
    return hashlib.sha256(b"".join(y[k].tobytes() for k in SHAPES)).hexdigest()


def cpu(model, fixture, out):
    import torch

    from dpa4c_ascend.data import digest as input_digest
    from dpa4c_ascend.data import fixture as batch
    from dpa4c_ascend.model import load
    from dpa4c_ascend.reference import evaluate

    if torch.cuda.is_available():
        raise RuntimeError("Run references with CUDA_VISIBLE_DEVICES='' and DEVICE=cpu")
    if hashlib.sha256(model.read_bytes()).hexdigest() != ARTIFACTS[FORMAT]:
        raise ValueError("Wrong checkpoint")
    art = load(model)
    with np.load(fixture, allow_pickle=False) as z:
        x, t = batch(z, art.elements)
    if input_digest(x, t) != INPUT_DIGEST:
        raise ValueError("Input mismatch. Set ATEN_CPU_CAPABILITY=default on x86 before launch")
    ref = values({k: v.numpy() for k, v in evaluate(art, x, t, chunk=64).items()})
    write_arrays(out, dict(input_sha256=INPUT_DIGEST, model_sha256=ARTIFACTS[FORMAT], **ref))
    print("Reference digest", digest(ref))


def compare(folder, ref_file):
    with np.load(ref_file, allow_pickle=False) as z:
        if str(z["input_sha256"]) != INPUT_DIGEST or str(z["model_sha256"]) != ARTIFACTS[FORMAT]:
            raise ValueError("Wrong reference inputs or weights")
        reference = values(z)
    record = json.loads((folder / "windows.json").read_text())
    if (
        record["engine"]["model_sha256"] != ARTIFACTS[FORMAT]
        or record["checks"][0]["input_sha256"] != INPUT_DIGEST
    ):
        raise ValueError("Wrong measurement inputs or weights")
    with np.load(folder / "outputs.npz", allow_pickle=False) as z:
        out = values(z)
    if digest(out) != record["output_sha256"]:
        raise ValueError("Prediction fingerprint changed")
    print(
        json.dumps(
            dict(cpu_sha256=digest(reference), errors=errors(out, reference)),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    q = commands.add_parser("reference")
    q.add_argument("model", type=Path)
    q.add_argument("fixture", type=Path)
    q.add_argument("output", type=Path)
    q = commands.add_parser("compare")
    q.add_argument("folder", type=Path)
    q.add_argument("reference", type=Path)
    a = p.parse_args()
    if a.action == "reference":
        cpu(a.model, a.fixture, a.output)
    else:
        compare(a.folder, a.reference)


if __name__ == "__main__":
    main()
