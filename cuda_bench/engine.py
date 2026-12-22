"""Benchmark the upstream DeePMD model and its native PyTorch/CUDA graph builders."""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from collections import Counter
from pathlib import Path

import torch

WEIGHTS = {
    "pt": "3560f0ff366268c4462b0e06f9a704ef6d84d4edfe9cab411f43850d4e7221c6",
    "pt2": "e785f49a50bfe4e771313546c8e7c8300affb3182449c67b6d4326482791f1dc",
}
KEYS = ("energy", "force", "virial")


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as src:
        for part in iter(lambda: src.read(2**20), b""):
            h.update(part)
    return h.hexdigest()


def math_mode(tf):
    from deepmd.pt_expt.train.utils import infer_matmul_precision

    level = infer_matmul_precision()
    if level != ("high" if tf else "highest"):
        raise RuntimeError("Unexpected DP_TF32_INFER policy")
    torch.set_float32_matmul_precision(level)


def register_cuda():
    """Load only upstream CUDA operators and check that the fused fitter is available."""
    if os.environ.get("DP_CUDA_INFER") != "2":
        raise RuntimeError("Set DP_CUDA_INFER=2 before model construction")
    info = {}
    if os.environ.get("DEEPMD_CUDA_OPS"):
        lib = Path(os.environ["DEEPMD_CUDA_OPS"]).resolve(strict=True)
        info["extension_sha256"] = file_hash(lib)
        torch.ops.load_library(str(lib))
    from deepmd.kernels.cuda import edge_force_virial, graph_fitting
    from deepmd.kernels.cuda.dpa4c import canonical
    from deepmd.kernels.utils import cuda_infer_level

    for module in (canonical, edge_force_virial, graph_fitting):
        module.ensure_registered()
    if cuda_infer_level() != 2 or not graph_fitting.op_available():
        raise RuntimeError("Official CUDA fitting operators missing. See docs/h100.md.")
    return info


def upstream_ops(profile):
    return dict(Counter(e.name for e in profile.events() if e.name.startswith("deepmd::")))


def check_fitting(trace):
    for op in ("deepmd::graph_fitting", "deepmd::graph_fitting_backward"):
        if not trace.get(op):
            raise RuntimeError(("Missing official .pt kernel", op, trace))


class Engine:
    def __init__(self, fmt, prec):
        if fmt not in WEIGHTS or prec not in ("fp32", "tf32"):
            raise ValueError((fmt, prec))
        self.fmt, self.prec = fmt, prec
        path = Path(os.environ[fmt.upper()]).resolve()
        actual = file_hash(path)
        if actual != WEIGHTS[fmt]:
            raise ValueError(("Model SHA256 mismatch", fmt, actual))
        self.meta = dict(
            model_sha256=actual,
            fmt=fmt,
            precision=prec,
            torch=str(torch.__version__),
            device=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
        )
        tf = prec == "tf32"
        self.meta.update(register_cuda())
        math_mode(tf)
        if fmt == "pt":
            from deepmd.infer import DeepPot

            self.dp = DeepPot(str(path), auto_batch_size=False)
            m = getattr(self.dp.deep_eval, "_dpmodel", None)
            if m is None:
                m = self.dp.deep_eval.dp.model["Default"]
            m.eval()
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            canonical = {
                k.replace(".original_model.", ".", 1): v
                for k, v in ckpt.get("model", ckpt).items()
                if ".compiled_forward_lower." not in k and "._task_" not in k
            }
            for name, param in m.named_parameters():
                if not torch.equal(
                    param.detach().cpu(),
                    canonical["model.Default." + name].to(dtype=param.dtype),
                ):
                    raise ValueError(("Parameter mismatch", name))
            from deepmd.kernels.cuda.graph_fitting import fitting_eligible

            if (
                m.training
                or m.get_rcut() != 6.0
                or m.atomic_model.descriptor.compress
                or not fitting_eligible(m.atomic_model.fitting_net)
            ):
                raise ValueError("Expected raw .pt with a 6 Å cutoff and eligible energy network")
            self.runner = m
            self.elements = list(m.get_type_map())
            self.meta.update(
                parameter_count=sum(p.numel() for p in m.parameters()),
                parameter_dtypes=sorted(set(str(p.dtype) for p in m.parameters())),
            )
        else:
            with zipfile.ZipFile(path) as z:
                meta = json.loads(z.read("model/extra/metadata.json"))
            if (
                meta["default_chg_spin"] != [0, 1]
                or meta["rcut"] != 6.0
                or meta["lower_input_kind"] != "dpa4c_canonical"
            ):
                raise ValueError("Unexpected package contract")
            self.elements = meta["type_map"]
            target = Path(os.environ["PT2_CUDA_" + prec.upper()]).resolve()
            from .export import content

            source = content(path)
            if source != content(target):
                raise ValueError("CUDA export does not contain the same compressed model")
            self.meta.update(cuda_package_sha256=file_hash(target), payload_sha256=source)
            from deepmd.infer import DeepPot

            self.dp = DeepPot(str(target), auto_batch_size=False)
            backend = self.dp.deep_eval
            if (
                backend._charge_state_fold is None
                or backend.get_rcut() != 6.0
                or list(backend.get_type_map()) != self.elements
            ):
                raise ValueError("Unexpected loaded CUDA charge, cutoff or type contract")
            self.runner = backend._pt2_runner
            self.meta.update(
                charge_spin=backend.metadata["default_chg_spin"],
                charge_constants=backend.metadata["charge_state_constants"],
                runtime_charge="DeepEval._apply_charge_state",
            )
            from deepmd.pt_expt.utils.graph_builder import resolve_auto_graph_builder

            if resolve_auto_graph_builder("cuda", nf=2) != "dense":
                raise RuntimeError("The reference environment uses the upstream dense builder")
        math_mode(tf)
        self.meta.update(
            dp_tf32_infer=int(tf),
            matmul=torch.get_float32_matmul_precision(),
            upstream="8cfd46e37448feca361ff3427a6c2b514ce5a2bb",
            entry="model.forward" if fmt == "pt" else "dpa4c_canonical",
            graph=self.runner._resolve_graph_method(None) if fmt == "pt" else "dense",
            cuda_infer=int(os.environ["DP_CUDA_INFER"]),
        )
        self.check()
        import deepmd

        self.meta["deepmd"] = deepmd.__version__

    def check(self):
        if torch.backends.cuda.matmul.allow_tf32 != (self.prec == "tf32"):
            raise RuntimeError("Math policy changed")

    def graph(self, x, t):
        if self.fmt == "pt":
            # For diagnostics only. During timing the upstream model builds the graph.
            from deepmd.pt_expt.utils.graph_builder import (
                build_neighbor_graph_for_method,
            )

            m = self.runner
            return build_neighbor_graph_for_method(
                m._resolve_graph_method(None),
                x,
                t,
                None,
                m.get_rcut(),
                m.atomic_model.pair_excl,
            )
        from deepmd.dpmodel.utils.neighbor_graph import build_neighbor_graph

        return build_neighbor_graph(x, t, None, 6.0, canonicalize=True)

    def __call__(self, x, t):
        f, n = x.shape[:2]
        if self.fmt == "pt":
            out = self.runner(x, t)
        else:
            from dataclasses import replace
            from deepmd.pt_expt.utils.canonical_graph import (
                canonical_graph_from_neighbor_graph,
            )

            graph = self.graph(x, t)
            # Follow DeepEval._eval_model_graph, including default charge/spin initialization.
            # Only the official loader decides whether its constants need rebuilding.
            self.dp.deep_eval._apply_charge_state(None)
            # Every atom is local for a non-periodic system. Follow the .pt2 ABI.
            compact = canonical_graph_from_neighbor_graph(replace(graph, n_local=graph.n_node))
            out = self.runner(
                t.reshape(-1),
                compact.n_node,
                compact.n_local,
                compact.source,
                compact.edge_vec,
                compact.destination_row_ptr,
                compact.source_row_ptr,
                compact.source_order,
            )
        return (
            out["energy"].detach().reshape(f),
            out["force"].detach().reshape(f, n, 3),
            out["virial"].detach().reshape(f, 3, 3),
        )

    def probe(self, x, t):
        self.check()
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as p:
            self(x, t)
            torch.cuda.synchronize()
        names = Counter(
            e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA
        )
        matrix = {
            k: v
            for k, v in names.items()
            if any(kw in k.lower() for kw in ("gemm", "tf32", "xmma", "cutlass", "matmul"))
        }
        kernels = sum(v for k, v in matrix.items() if "tf32" in k.lower())
        upstream = upstream_ops(p)
        if self.fmt == "pt":
            check_fitting(upstream)
        return dict(
            cuda_events=sum(names.values()),
            tf32_kernels=kernels,
            matrix=matrix,
            upstream_ops=upstream,
        )
