"""Production entry point for isolated systems of 32 atoms in a dedicated worker."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from .data import inputs
from .model import load, require
from .route import FORMAT, PRECISION


def capacity_for(n: int) -> int:
    require(n > 0, "At least one structure is required")
    return next(k for k in (64, 256, 1024, 6144) if k >= min(n, 6144))


def _setup(device, hf32):
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        raise RuntimeError("An Ascend device is required for prediction")
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = False
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    torch.npu.conv.allow_hf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.npu.matmul.allow_hf32 = hf32


def _merge_reference(outputs, flagged, reference):
    """Retain the CPU model's dtype on replacement, including large double virials."""
    for key, target in outputs.items():
        values = reference[key].detach().numpy()
        merged = target.astype(np.result_type(target, values), copy=False)
        merged[flagged] = values.reshape(len(flagged), *target.shape[1:])
        outputs[key] = merged


class Predictor:
    """Load a trusted .pt or .pt2 once and reuse a captured graph across input batches.

    Use one worker process per device. First call compiles the graph. Atoms with
    separation below 0.5 Å trigger the original CPU reference for that frame.
    """

    def __init__(self, model: str | Path, precision: str = PRECISION, device: int = 0):
        require(precision == PRECISION, f"Expected {PRECISION} on this branch")
        require(Path(model).suffix == "." + FORMAT, f"Expected a .{FORMAT} model")
        require(isinstance(device, int) and device >= 0, "Expected a nonnegative device index")
        self.path = Path(model)
        self.hf32 = precision == "hf32"
        self.artifact = load(self.path)
        _setup(device, self.hf32)
        self.device = torch.device("npu", device)
        self._lock = threading.RLock()
        self._graph = None
        self._species = frozenset()
        self.last_fallback_frames = ()

    @property
    def elements(self):
        return self.artifact.elements

    def _tensors(self, x, z):
        """Make the type-dependent correction from this input, never from a prior replay."""
        flat = z.reshape(-1)
        return x.to(self.device), flat.to(self.device), self.artifact.bias[flat, None]

    def _ensure_graph(self, x, z, species):
        if (
            self._graph is not None
            and self._graph.frames == len(x)
            and species.issubset(self._species)
        ):
            return self._graph
        from .graph import Graph

        self._graph = None
        self._species = frozenset()
        self._graph = Graph(self.artifact, sorted(species), self.hf32, x, z)
        self._species = species
        return self._graph

    def _prepare(self, x, z, species):
        args = self._tensors(x, z)
        return self._ensure_graph(args[0], args[1], species), args

    def predict(self, data: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Return independent NumPy arrays, with shapes (B,), (B,32,3) and (B,3,3).

        coord in Å, Z=atomic numbers or atype=model indices. No periodic images.
        All energy offsets are included in eV. Force is in eV/Å and virial in eV.
        A batch containing CPU fallback frames preserves the wider of the CPU
        and device dtypes for each returned array.
        """
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "Run outside torch.inference_mode() so the force graph can be captured"
            )
        coords, types = inputs(data, self.elements)
        x, z = torch.from_numpy(coords), torch.from_numpy(types)
        n = len(x)
        size = capacity_for(n)
        # Type IDs were range-checked by inputs(). Count them in linear time.
        species = frozenset(map(int, np.flatnonzero(np.bincount(types.ravel()))))
        outputs = {
            "energy": np.empty(n, np.float64),
            "force": np.empty((n, 32, 3), np.float32),
            "virial": np.empty((n, 3, 3), np.float32),
        }
        with self._lock, torch.npu.device(self.device):
            self.last_fallback_frames = ()
            flagged = []
            for start in range(0, n, size):
                stop = min(n, start + size)
                rows = stop - start
                xx, zz = x[start:stop], z[start:stop]
                if rows < size:
                    index = torch.arange(size) % rows
                    xx, zz = xx[index], zz[index]
                graph, args = self._prepare(xx, zz, species)
                y, _ = graph.replay(*args, host_output=True)
                for key, target in outputs.items():
                    view = target[start:stop]
                    view[:] = y[key][:rows].numpy().reshape(view.shape)
                bad = torch.nonzero((graph.alerts[:rows] > 0).any(1)).flatten()
                flagged.extend(start + int(i) for i in bad)
            if flagged:
                from .reference import evaluate

                self.last_fallback_frames = tuple(flagged)
                reference = evaluate(self.artifact, x[flagged], z[flagged])
                _merge_reference(outputs, flagged, reference)
            if any(not np.isfinite(a).all() for a in outputs.values()):
                raise FloatingPointError("Non-finite energy, force or virial")
        return outputs
