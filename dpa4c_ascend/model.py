"""Read the frozen DeePMD artifacts. This module can run on a CPU-only host."""

from __future__ import annotations

import copy
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _native_constants(descriptor):
    from deepmd.kernels.cuda.dpa4c import graph_compress as gc

    d = descriptor
    profile = gc.descriptor_profile(d.channels, d.lmax, False)
    cache = gc.build_charge_state_artifacts(d, d.default_chg_spin)
    records, entries, values = gc.coupling_records(profile.channels, profile.lmax)
    return (
        d.radial_basis.adam_freqs,
        cache["pair_film"],
        cache["pair_mixing"],
        cache["type_embedding"],
        gc._build_readout_matrices(d, profile, torch.device("cpu")),
        torch.as_tensor(gc._coupling_meta(records), dtype=torch.int32),
        torch.as_tensor(entries, dtype=torch.int32),
        torch.as_tensor(values, dtype=torch.float32),
        d.mean.detach().float().contiguous(),
        d.stddev.detach().float().reciprocal().contiguous(),
    )


def _uncompressed(path):
    from deepmd.pt_expt.model.get_model import get_model
    from deepmd.pt_expt.train.wrapper import ModelWrapper

    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    model = get_model(copy.deepcopy(state["_extra_state"]["model_params"]))
    ModelWrapper(model).load_state_dict(state, strict=True)
    d = model.atomic_model.descriptor
    require(
        not d.compress
        and d.radial_basis.basis_type == "bessel"
        and not d.radial_basis.apply_envelope
        and d.radial_modes == 4
        and list(d.radial_embedding.mlp_layers) == [16, 344, 128]
        and d.radial_embedding.output_scale == 1,
        "Expected the uncompressed 16/344/128 DPA4C checkpoint with four radial modes",
    )
    return model


def _compressed(path):
    from deepmd.pt_expt.model.model import BaseModel
    from deepmd.pt_expt.utils.serialization import serialize_from_file

    with zipfile.ZipFile(path) as archive:
        meta = json.loads(archive.read("model/extra/metadata.json"))
    require(
        meta.get("lower_input_kind") == "dpa4c_canonical"
        and meta.get("graph_edge_dtype") == "float32",
        "Expected a canonical FP32 DPA4C archive",
    )
    # Load the serialized DeePMD model. CUDA-specific compiled code is never executed.
    model = BaseModel.deserialize(serialize_from_file(str(path))["model"])
    require(model.atomic_model.descriptor.compress, "Missing compressed radial table")
    return model


@dataclass(frozen=True)
class Artifact:
    model: Any
    compressed: bool
    tensors: tuple[torch.Tensor, ...]
    fitting: Any
    bias: torch.Tensor
    elements: tuple[str, ...]
    step: float
    eps: float

    @property
    def descriptor(self):
        return self.model.atomic_model.descriptor


@torch.no_grad()
def load(path: str | Path) -> Artifact:
    from deepmd.kernels.cuda.dpa4c import graph_compress as gc
    from deepmd.kernels.cuda.graph_fitting import fitting_operator_arguments

    path = Path(path)
    require(path.suffix in (".pt", ".pt2"), "Expected .pt or .pt2")
    compressed = path.suffix == ".pt2"
    model = (_compressed(path) if compressed else _uncompressed(path)).eval().requires_grad_(False)
    d = model.atomic_model.descriptor
    require(
        d.spin is None
        and list(d.default_chg_spin) == [0, 1]
        and d.lmax == 3
        and d.channels == 128
        and model.get_rcut() == 6.0,
        "Only the spin-free DPA4C(128, lmax=3), charge/spin [0,1], cutoff 6 Å is supported",
    )
    if compressed:
        tensors = gc.compressed_operator_arguments(d)[:10]
        step, maximum, cutoff, eps, floor = d._compression_scalars
        require(
            maximum == cutoff == 6
            and floor == 0.25
            and step > 0
            and tensors[0].shape[1] == 792
            and abs(step * tensors[0].size(0) - 6) < 1e-6,
            "Incompatible spline grid",
        )
    else:
        tensors = _native_constants(d)
        step, eps = 6.0, d._EPS
    net = model.atomic_model.fitting_net
    fit = fitting_operator_arguments(net)
    require(
        len(fit.weights) == 3
        and fit.weights[0].shape == (541, 384)
        and all(w.shape == (384, 384) for w in fit.weights[1:])
        and all(b.numel() == 384 for b in fit.biases)
        and all(fit.residuals[1:])
        and fit.head_weight.numel() == 384
        and fit.activation == 1,
        "Expected one 541→384 and two residual 384→384 SiLU layers",
    )
    bias = (net.bias_atom_e[:, 0] + model.atomic_model.out_bias[0, :, 0]).double()
    elements = tuple(model.get_type_map())
    require(tensors[3].shape == (len(elements) + 1, 128), "Incompatible embedding shape")
    return Artifact(model, compressed, tuple(tensors), fit, bias, elements, float(step), float(eps))
