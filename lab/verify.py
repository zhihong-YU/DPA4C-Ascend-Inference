"""Compare complete outputs of the same checkpoint with independent CPU evaluation."""

import math
import os
import torch
import numpy as np

from dpa4c_ascend.reference import _canonical
from dpa4c_ascend.metrics import LIMITS, UNITS


def reference(artifact, x, t):
    n = x.size(1)
    if n > 1024:
        from .crystal_reference import carbon_reference

        return carbon_reference(artifact, x, t)
    shapes = {"energy": (), "virial": (3, 3), "force": (n, 3)}
    reference = {k: [] for k in shapes}
    chunk = max(1, min(32, 32768 // (n * n)))
    for a, z in zip(x.split(chunk), t.split(chunk), strict=True):
        if artifact.compressed:
            result, _ = _canonical(
                artifact, a, z.flatten(), artifact.descriptor._compression_scalars
            )
        else:
            result = artifact.model(a, z)
        for k, shape in shapes.items():
            reference[k].append(result[k].detach().reshape(len(a), *shape))
    return {k: torch.cat(parts).double().numpy() for k, parts in reference.items()}


def errors(pred, ref, n):
    metrics = {}
    for k, expected in ref.items():
        actual = pred[k].astype("d", copy=False)
        scale = n if k == "energy" else 1
        assert actual.shape == expected.shape
        delta = (actual - expected) / scale
        assert np.isfinite(delta).all()
        s = float(np.square(delta).sum())
        r = float(np.square(expected / scale).sum())
        rmse = math.sqrt(s / delta.size)
        metrics[k] = dict(
            squared_error=s,
            squared_reference=r,
            count=delta.size,
            rmse=rmse,
            max_abs=float(np.abs(delta).max()),
            unit=UNITS[k],
            relative_l2_pct=100 * math.sqrt(s / r) if r else None,
            limit=LIMITS[k],
            passed=rmse <= LIMITS[k],
        )
    return metrics


def validate(trial, count=32):
    x, t = trial.x, trial.t
    n = trial.n
    idx = np.linspace(0, len(x) - 1, min(len(x), count), dtype=np.int64)
    select = torch.from_numpy(idx)
    from dpa4c_ascend.benchmark import output_digest

    path = os.environ.get("DPA_CPU_REFERENCE")
    ahead = bool(
        path and n in (360448, 32768) and trial.info["case"] == "diamond" and len(idx) == 1
    )
    if ahead:
        from .targets import fetch

        ref = fetch(path, trial, x[select], t[select])
    else:
        ref = reference(trial.p.artifact, x[select], t[select])
    y = {k: v[idx] for k, v in trial.first.items()}
    return dict(
        frames=len(idx),
        frame_ids=idx.tolist(),
        errors=errors(y, ref, n),
        cpu_sha256=output_digest(ref),
        prepared=ahead,
        max_abs_net_force=float(np.abs(y["force"].astype("d").sum(axis=1)).max()),
    )
