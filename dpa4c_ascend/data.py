"""Input validation and evaluation fixture preparation for isolated systems."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np


def inputs(data, elements):
    if {
        "pbc",
        "box",
        "cell",
        "cells",
        "lattice",
        "charge",
        "spin",
        "fparam",
        "aparam",
        "mapping",
    } & set(data):
        raise ValueError("Expected isolated structures with only default charge_spin")
    if "coord" not in data or ("Z" in data) == ("atype" in data):
        raise ValueError(
            "Provide coord and exactly one of Z (atomic numbers) or atype (model indices)"
        )
    x = np.asarray(data["coord"])
    if x.ndim != 3 or len(x) == 0 or x.shape[1:] != (32, 3) or x.dtype.kind != "f":
        raise ValueError("Expected floating-point coord with shape (B,32,3), B>0")
    if not np.isfinite(x).all() or np.max(np.abs(x)) > np.sqrt(np.finfo(np.float32).max / 16):
        raise ValueError("Coordinates must be finite and squared distances must fit FP32")
    if "charge_spin" in data:
        state = np.asarray(data["charge_spin"])
        if state.shape not in ((len(x), 2), (2,)) or not np.all(state == [0, 1]):
            raise ValueError("This model only supports charge_spin=[0,1]")
    index = "atype" in data
    ids = np.asarray(data["atype"] if index else data["Z"])
    if ids.shape not in ((32,), (len(x), 32)) or ids.dtype.kind not in "iu":
        raise ValueError("Expected integer Z or atype of shape (32,) or (B,32)")
    if index:
        if int(ids.min()) < 0 or int(ids.max()) >= len(elements):
            raise ValueError("Model index outside the type map")
        mapped = ids
    else:
        from ase.data import chemical_symbols

        lut = np.full(len(chemical_symbols), -1, dtype=np.int64)
        for z, symbol in enumerate(chemical_symbols[1:], start=1):
            if symbol in elements:
                lut[z] = elements.index(symbol)
        if int(ids.min()) <= 0 or int(ids.max()) >= len(lut):
            raise ValueError("Atomic number outside the periodic table")
        mapped = lut[ids.astype(np.int64, copy=False)]
        if np.any(mapped < 0):
            raise ValueError("Unknown chemical element")
    if mapped.ndim == 1:
        mapped = np.broadcast_to(mapped, (len(x), 32))
    return (
        np.require(x, dtype=np.float32, requirements=["C", "W", "A"]),
        np.require(mapped, dtype=np.int64, requirements=["C", "W", "A"]),
    )


def digest(coord, types):
    h = hashlib.sha256()
    h.update(coord.numpy().tobytes())
    h.update(types.numpy().tobytes())
    return h.hexdigest()


def fixture(data, elements):
    """Reproduce the 6144-frame workload from the original multi-charge NPZ."""
    import torch

    if not {"coord", "charge_spin", "Z"} <= set(data):
        raise ValueError("The fixture requires coord, Z and charge_spin")
    cs = np.asarray(data["charge_spin"])
    if cs.shape != (len(data["coord"]), 2):
        raise ValueError("Fixture charge_spin must be (B,2)")
    idx = np.flatnonzero((cs == [0, 1]).all(1))
    if len(idx) != 11:
        raise ValueError("Expected 11 reference structures with charge_spin=[0,1]")
    x, t = inputs(dict(coord=data["coord"][idx], Z=data["Z"][idx]), elements)
    pick = np.arange(6144) % len(x)
    noise = torch.randn(
        (6144, 32, 3), dtype=torch.float32, generator=torch.Generator().manual_seed(1207)
    )
    return torch.from_numpy(x[pick]) + noise * 0.05, torch.from_numpy(t[pick])


def write_arrays(path, values):
    """Publish only a complete archive. Never replace an existing input or prediction."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Prediction path must end in .npz")
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        np.savez(tmp, **values)
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
