"""Reproduce the logical per-batch operation ledger on CPU using PyTorch dispatch."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from dpa4c_ascend.data import digest, fixture
from dpa4c_ascend.metrics import ARTIFACTS, EDGES, INPUT_DIGEST, sha256
from dpa4c_ascend.model import load
from dpa4c_ascend.reference import _canonical


class Ledger(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.data = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func._schema.name.split("::")[-1]
        if isinstance(out, torch.Tensor) and out.is_floating_point():
            n = out.numel()
            if name in ("mm", "bmm", "addmm"):
                n *= 2 * args[int(name == "addmm")].shape[-1] + int(name == "addmm")
            elif name == "sum":
                n = args[0].numel() - n
            elif name in ("index_add_", "index_add"):
                n = args[3].numel()
            elif name in ("index_put", "index_put_", "_index_put_impl_"):
                n = args[2].numel() if len(args) > 3 and args[3] else 0
            elif name in ("silu", "silu_backward"):
                # sigmoid = 1/(1+exp(-x)); forward x*s, backward g*s*(1+x*(1-s)).
                n *= 5 if name == "silu" else 9
            elif name in (
                "add",
                "add_",
                "sub",
                "rsub",
                "mul",
                "div",
                "sqrt",
                "floor",
                "sin",
                "cos",
                "exp",
                "sigmoid",
                "sigmoid_backward",
                "neg_",
                "cos_",
                "exp_",
                "reciprocal",
                "pow",
                "neg",
            ):
                pass
            elif name in (
                "alias",
                "split",
                "narrow",
                "copy_",
                "reshape",
                "contiguous",
                "_local_scalar_dense",
                "empty",
                "expand_as",
                "unsqueeze",
                "view",
                "index",
                "detach",
                "_to_copy",
                "clamp",
                "slice",
                "select",
                "permute",
                "ones_like",
                "stack",
                "cat",
                "zeros",
                "_unsafe_view",
                "transpose",
                "expand",
                "clone",
                "squeeze",
                "diagonal",
                "ones",
                "full",
                "where",
                "t",
                "new_zeros",
                "select_backward",
                "diagonal_backward",
                "index_select",
                "slice_backward",
                "scalar_tensor",
            ):
                return out
            else:
                raise RuntimeError(f"Unclassified floating-point operation {func}")
            self.data[str(func) + "@" + str(out.dtype)] += n
        return out


def recount(model, source):
    from deepmd.kernels.cuda.dpa4c import graph_compress as gc

    fmt = model.suffix[1:]
    if fmt not in ARTIFACTS or sha256(model) != ARTIFACTS[fmt]:
        raise ValueError("Use the checkpoint specified in the operation ledger")
    art = load(model)
    desc = art.descriptor
    with np.load(source, allow_pickle=False) as data:
        x, t = fixture(data, art.elements)
    if digest(x, t) != INPUT_DIGEST or len({row.tobytes() for row in x.numpy()}) != 6144:
        raise ValueError("Not the recorded 6144-frame input")

    def direct(_table, radius, _step, _maximum, _channels):
        basis = desc.radial_basis.call(radius[:, None])
        hidden = desc.radial_embedding.call_hidden(basis)
        return torch.cat(
            (desc.radial_embedding.call_output(hidden), desc.radial_mode_head(hidden)), -1
        )

    # The CPU counting process uses the same descriptor for both formats.
    # Only the .pt route substitutes its actual radial network at the table call.
    # The public accuracy reference separately runs the full .pt model.
    if art.compressed:
        context = nullcontext()
        scalars = desc._compression_scalars
    else:
        context = patch.object(gc, "_table_lookup", direct)
        scalars = (1.0, 6.0, 6.0, art.eps, 0.25)
    total = Counter()
    edges = 0
    blocks = 0
    with context:
        for a, z in zip(x.split(128), t.split(128), strict=True):
            with Ledger() as recorder:
                predictions, live = _canonical(art, a, z.flatten(), scalars)
            if not all(torch.isfinite(y).all() for y in predictions.values()):
                raise FloatingPointError("CPU outputs are non-finite")
            edges += live
            total += recorder.data
            blocks += 1
    if edges != EDGES:
        raise ValueError(f"Unexpected directed edge count {edges}")
    work = sum(total.values())
    return dict(
        edges=edges,
        flops=work,
        arithmetic=dict(total),
        sum_join=blocks - 1,
        logical_flops=work + blocks - 1,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument(
        "--ledger",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs" / "operations.json",
    )
    args = p.parse_args()
    result = recount(args.model, args.input)
    print(json.dumps(result, indent=2))
    expected = json.loads(args.ledger.read_text(encoding="utf-8"))[args.model.suffix[1:]]
    if result != expected:
        raise RuntimeError("Arithmetic ledger differs. Check the DeePMD and PyTorch revisions.")


if __name__ == "__main__":
    main()
