"""Audit the logical uncompressed H100 workload on the actual .pt computation graph.

Run separately from timing. Record the original, pre-fusion ATen model with a
read-only dispatch observer. The same weights, input chunks, dense graph
builder, energy, force and virial as the timed runs are required.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

# The 3.2.0 graph. Each elementary float arithmetic operation counts as one,
# including a transcendental. Memory movement, indexing and comparisons cost zero.
NON_ARITHMETIC = frozenset(
    """_to_copy _unsafe_view alias cat clamp clone detach eq expand
    ge gt index index_select le lt lift_fresh new_zeros ones_like permute scalar_tensor
    select select_backward slice slice_backward squeeze stack t transpose unsqueeze view
    where zeros zeros_like empty empty_like new_empty empty_strided full full_like copy_
    repeat_interleave gather new_full arange masked_fill_ masked_fill as_strided
    isfinite isnan isinf contiguous to zero_ fill_ split split_with_sizes""".split()
)
POINT = {
    "add": 1,
    "add_": 1,
    "sub": 1,
    "mul": 1,
    "div": 1,
    "rsub": 1,
    "neg": 1,
    "sqrt": 1,
    "sin": 1,
    "cos": 1,
    "tanh": 1,
    "sigmoid": 4,
    "silu": 5,
    "silu_backward": 9,
    "sigmoid_backward": 3,
}


def cost(name, inputs, outputs, exponent=None, alpha=1):
    op = name.split(".")[1]
    if op in NON_ARITHMETIC:
        return 0
    n = sum(outputs)
    if op in ("mm", "bmm"):
        return 2 * n * inputs[0][-1]
    if op in POINT:
        return n * (POINT[op] + int(alpha != 1 and op in ("add", "add_", "sub")))
    if op == "pow":
        return n * (0 if exponent in (0, 1) else 2 if exponent == 3 else 1)
    import math

    if op == "linalg_vector_norm":
        return 2 * math.prod(inputs[0])
    if op == "sum":
        return math.prod(inputs[0]) - n
    if op == "index_add":
        return math.prod(inputs[-1])
    raise ValueError(f"Unclassified floating-point operation {name}")


def observe(model, x, types):
    import torch
    from torch.utils._pytree import tree_flatten
    from torch.utils._python_dispatch import TorchDispatchMode

    by_op = Counter()
    projection = []

    class Ledger(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kw = kwargs or {}
            output = func(*args, **kw)
            ins = [v for v in tree_flatten((args, kw))[0] if isinstance(v, torch.Tensor)]
            outs = [
                v.numel()
                for v in tree_flatten(output)[0]
                if isinstance(v, torch.Tensor) and v.is_floating_point()
            ]
            if not outs and not any(u.is_floating_point() for u in ins):
                return output
            name = str(func)
            shapes = [list(t.shape) for t in ins]
            value = cost(
                name,
                shapes,
                outs,
                args[1] if name.startswith("aten.pow.") else None,
                kw.get("alpha", 1),
            )
            if value:
                by_op[name] += value
            if name == "aten.mm.default" and shapes[1] == [688, 768]:
                projection.append(dict(inputs=shapes, flop=value))
            return output

    with Ledger():
        pred = model(x, types)
    if not all(bool(torch.isfinite(pred[k]).all()) for k in ("energy", "force", "virial")):
        raise RuntimeError("Nonfinite model output")
    if len(projection) != 1:
        raise RuntimeError("Unexpected number of per-edge projections")
    return dict(operators=dict(by_op), flops=sum(by_op.values()), projection=projection[0])


def count(spec, model, elements, device, shard=0, first=False):
    from deepmd.pt_expt.utils.graph_builder import build_neighbor_graph_for_method
    from .data import parts, split_sizes
    from lab.cases import make
    from dpa4c_ascend.data import digest

    c = spec["case"]
    fixed = c["kind"] == "fixed"
    size = c["frames"] // (16 if fixed else 1)
    f, n = c["frames"], c["n"]
    x, t, _ = make(c["case"], n, f, 0 if fixed else shard, elements)
    if fixed:
        region = slice(shard * size, (shard + 1) * size)
        x, t = x[region], t[region]
    h = digest(x, t)
    if c["fmt"] != "pt" or h != spec["ref"][shard]["input_sha256"]:
        raise ValueError("Expected matching raw .pt workload")
    method = model._resolve_graph_method(None)
    if method != "dense":
        raise ValueError("This ledger is specific to the upstream dense builder")
    rows = []
    sizes = split_sizes(size, parts(spec))
    for u, z in zip(x.split(sizes), t.split(sizes), strict=True):
        u, z = u.to(device), z.to(device)
        graph = build_neighbor_graph_for_method(
            method, u, z, None, model.get_rcut(), model.atomic_model.pair_excl
        )
        e = int(graph.edge_mask.count_nonzero().item())
        del graph
        totals = observe(model, u, z)
        if totals["projection"]["inputs"] != [[e + 2, 688], [688, 768]]:
            raise ValueError("Expected two masked guard rows")
        rows.append(dict(f=len(u), n=n, e=e, **totals))
        if first:
            break
    return dict(tag=spec["tag"], input_sha256=h, shard=shard, device=str(device), chunks=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("specs", type=Path, nargs="+")
    p.add_argument("--device", type=int, choices=range(8), default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument(
        "--first",
        action="store_true",
        help="Inspect only the first inference call in the requested shard",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    from .env import configure

    configure(args.device, "fp32")
    os.environ["DP_CUDA_INFER"] = "0"
    import torch
    from deepmd.infer import DeepPot
    from .engine import WEIGHTS, file_hash, math_mode

    torch.set_num_threads(4)
    math_mode(False)
    path = os.environ["PT"]
    if file_hash(path) != WEIGHTS["pt"]:
        raise ValueError("Wrong model")
    dp = DeepPot(path, auto_batch_size=False)
    model = dp.deep_eval._dpmodel.eval()
    if model.atomic_model.descriptor.compress:
        raise ValueError("Expected uncompressed .pt")
    results = []
    for path in args.specs:
        tag = json.loads(path.read_text())
        ans = count(tag, model, dp.get_type_map(), "cuda", args.shard, args.first)
        print(
            ans["tag"],
            len(ans["chunks"]),
            sum(row["flops"] for row in ans["chunks"]),
            flush=True,
        )
        results.append(ans)
        torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        json.dump(results, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
