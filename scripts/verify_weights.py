"""Compare the actual learned tensors in the raw and compressed inference models."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch

from cuda_bench.engine import WEIGHTS, file_hash
from cuda_bench.export import content


def tensor_digest(tensors):
    h = hashlib.sha256()
    for key, value in sorted(tensors.items()):
        cpu = value.detach().cpu()
        h.update(key.encode())
        h.update(str((list(cpu.shape), str(cpu.dtype))).encode())
        h.update(cpu.contiguous().numpy().tobytes())
    return h.hexdigest()


def compare(raw, compressed):
    a, b = dict(raw), dict(compressed)
    shared = a.keys() & b.keys()
    same = {k: a[k] for k in shared if torch.equal(a[k], b[k]) and a[k].dtype == b[k].dtype}
    if set(same) != set(a):
        raise ValueError(("Missing or altered tensor", sorted(a.keys() - same.keys())))
    return dict(
        n_pt=len(a),
        n_pt2=len(b),
        matched=len(same),
        values=sum(v.numel() for v in same.values()),
        matched_sha256=tensor_digest(same),
        pt_sha256=tensor_digest(a),
        pt2_sha256=tensor_digest(b),
    )


def main():
    if torch.cuda.is_available():
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES='' and DEVICE=cpu for this comparison")
    from deepmd.infer import DeepPot
    from deepmd.pt_expt.model.model import BaseModel
    from deepmd.pt_expt.utils.serialization import serialize_from_file

    torch.set_num_threads(2)
    raw, compressed = os.environ["PT"], os.environ["PT2"]
    if file_hash(raw) != WEIGHTS["pt"] or file_hash(compressed) != WEIGHTS["pt2"]:
        raise ValueError("Unexpected model file digest")
    a = DeepPot(raw, auto_batch_size=False).deep_eval._dpmodel.eval()
    b = BaseModel.deserialize(serialize_from_file(compressed)["model"]).eval()
    if a.get_type_map() != b.get_type_map():
        raise ValueError("Atom type ordering changed")
    result = dict(
        weights=WEIGHTS,
        parameters=compare(a.named_parameters(), b.named_parameters()),
        buffers=compare(a.named_buffers(), b.named_buffers()),
        payload=content(compressed),
    )
    for name in ("PT2_CUDA_FP32", "PT2_CUDA_TF32"):
        if os.getenv(name) and content(os.environ[name]) != result["payload"]:
            raise ValueError(f"Compressed payload mismatch in {name}")
    proof = Path(__file__).resolve().parents[1] / "benchmarks" / "evidence" / "weights.json"
    if result != json.loads(proof.read_text()):
        raise ValueError("Tensors differ from the published manifest")
    print(
        "Both models have the same 23 parameter tensors (2,188,865 FP32 values) and 15 shared buffers."
    )


if __name__ == "__main__":
    main()
