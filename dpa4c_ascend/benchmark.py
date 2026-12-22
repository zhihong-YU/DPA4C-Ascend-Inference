"""Measure synchronized, single-card graph replay using fresh output checks."""

from __future__ import annotations

import hashlib
import time

import numpy as np
import torch

from .data import digest, fixture, inputs
from .metrics import errors, performance, sha256


def _outputs(values):
    n = len(values["energy"])
    output = {k: v.cpu().numpy().copy() for k, v in values.items()}
    output["virial"] = output["virial"].reshape(n, 3, 3)
    if any(not np.isfinite(v).all() for v in output.values()):
        raise FloatingPointError("Non-finite output detected")
    return output


def output_digest(output):
    signature = hashlib.sha256()
    for key in ("energy", "force", "virial"):
        signature.update(output[key].tobytes())
    return signature.hexdigest()


def accuracy(predictor, x, types, prediction):
    """Measure output drift from the original model on the same coordinates."""
    from .reference import evaluate

    ref = evaluate(predictor.artifact, x, types)
    return errors(prediction, {k: v.numpy() for k, v in ref.items()})


def verify(predictor, data, *, standard=False):
    if standard:
        x, types = fixture(data, predictor.elements)
    else:
        arrays = inputs(data, predictor.elements)
        x, types = map(torch.from_numpy, arrays)
    result = predictor.predict({"coord": x.numpy(), "atype": types.numpy()})
    return dict(
        frames=len(x),
        input_sha256=digest(x, types),
        fallback_frames=len(predictor.last_fallback_frames),
        output_sha256=output_digest(result),
        errors=accuracy(predictor, x, types, result),
    )


def benchmark(predictor, data, *, warmup=50, steps=200, check=False, include_samples=False):
    """Time the fixed workload only. Never substitute a CPU answer in timed output."""
    if warmup < 1 or steps < 1:
        raise ValueError("Warmup and measured steps must be positive")
    x, z = fixture(data, predictor.elements)
    key = digest(x, z)
    model_key = sha256(predictor.path)
    fmt = predictor.path.suffix[1:]
    precision = "hf32" if predictor.hf32 else "fp32"
    with predictor._lock, torch.npu.device(predictor.device):
        device = torch.npu.get_device_name(predictor.device.index)
        start = time.perf_counter()
        graph, args = predictor._prepare(x, z, frozenset(map(int, torch.unique(z).tolist())))
        torch.npu.synchronize()
        setup = time.perf_counter() - start
        for _ in range(warmup):
            values, edges = graph.replay(*args)
            torch.npu.synchronize()
        if (graph.alerts > 0).any():
            raise ValueError("Unusually close atoms in benchmark. Use predict or verify.")
        before = output_digest(_outputs(values))
        samples = []
        for _ in range(steps):
            torch.npu.synchronize()
            t0 = time.perf_counter_ns()
            values, last_edges = graph.replay(*args)
            torch.npu.synchronize()
            samples.append((time.perf_counter_ns() - t0) * 1.0e-6)
        prediction = _outputs(values)
        after = output_digest(prediction)
        if before != after or edges != last_edges or (graph.alerts > 0).any():
            raise RuntimeError("Warm and final predictions or live pair counts differ")
    timing = performance(
        samples,
        model_format=fmt,
        model_hash=model_key,
        precision=precision,
        device_name=device,
        frames=len(x),
        input_hash=key,
        edges=edges,
    )
    report = dict(
        format=fmt,
        precision=precision,
        device_name=device,
        frames=len(x),
        edges=edges,
        model_sha256=model_key,
        input_sha256=key,
        output_sha256=after,
        capture_and_prepare_s=setup,
        warmup=warmup,
        fallback_frames=0,
        **timing,
    )
    if include_samples:
        report["samples_ms"] = samples
    if check:
        report["errors"] = accuracy(predictor, x, z, prediction)
    return report
