"""Fixed-workload accounting and error measures. All percentages are on a 0–100 scale."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

FRAMES = 6144
ATOMS = 32
EDGES = 4_735_208
INPUT_DIGEST = "45498364473923815c4e36491e8eafd11ddee2da9d9cc6cdc764f267c5696d36"
ARTIFACTS = {
    "pt": "3560f0ff366268c4462b0e06f9a704ef6d84d4edfe9cab411f43850d4e7221c6",
    "pt2": "e785f49a50bfe4e771313546c8e7c8300affb3182449c67b6d4326482791f1dc",
}
LOGICAL_FLOPS = {"pt": 1_520_685_740_855, "pt2": 444_941_187_415}
PEAK_TFLOPS = {"fp32": 88.27871891699235, "hf32": 159.3713145415425}
LIMITS = {"energy": 1e-5, "force": 1e-4, "virial": 1e-3}
UNITS = {"energy": "eV/atom", "force": "eV/Å", "virial": "eV"}


def sha256(path: Path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def performance(
    timings,
    *,
    model_format,
    model_hash,
    precision,
    device_name,
    frames,
    input_hash,
    edges,
    fallback_frames=0,
):
    """MFU refers to the logical ATen work for one specific full EFV batch."""
    times = np.asarray(timings, dtype=np.float64)
    if (
        times.ndim != 1
        or not times.size
        or not np.isfinite(times).all()
        or not (times > 0).all()
        or frames <= 0
    ):
        raise ValueError("Expected positive finite step durations and frame count")
    if model_format not in ARTIFACTS or precision not in PEAK_TFLOPS:
        raise ValueError("Unsupported artifact or precision")
    mean = float(times.mean())
    result = dict(
        mean_ms=mean,
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        frames_per_s=frames * 1000 / mean,
        atoms_per_s=frames * ATOMS * 1000 / mean,
        steps=len(times),
    )
    conditions = {
        "checkpoint": model_hash == ARTIFACTS[model_format],
        "input": input_hash == INPUT_DIGEST,
        "frames": frames == FRAMES,
        "edges": edges == EDGES,
        "device": device_name == "Ascend910_9382",
        "fallback": fallback_frames == 0,
    }
    mismatch = [k for k, v in conditions.items() if not v]
    if mismatch:
        result.update(mfu_pct=None, unmatched=mismatch)
    else:
        flops = LOGICAL_FLOPS[model_format]
        peak = PEAK_TFLOPS[precision]
        result.update(
            mfu_pct=100 * flops / (mean * peak * 1.0e9), logical_flops=flops, peak_tflops=peak
        )
    return result


def errors(prediction, reference):
    """Compute norms over all elements of each output, not means of per-frame ratios."""
    report = {}
    n = len(reference["energy"])
    if n == 0:
        raise ValueError("Empty reference")
    for name, tail in (("energy", ()), ("force", (32, 3)), ("virial", (3, 3))):
        a = np.asarray(prediction[name], dtype=np.float64)
        b = np.asarray(reference[name], dtype=np.float64)
        if a.shape != b.shape or a.shape != (n, *tail):
            raise ValueError(f"Shape mismatch for {name}: {a.shape}, {b.shape}")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise FloatingPointError(f"Non-finite {name}")
        scale = ATOMS if name == "energy" else 1
        diff = (a - b).ravel() / scale
        reference_norm = float(np.linalg.norm(b.ravel() / scale))
        l2 = float(np.linalg.norm(diff))
        rmse = l2 / math.sqrt(diff.size)
        report[name] = dict(
            rmse=rmse,
            max_abs=float(np.max(np.abs(diff))),
            unit=UNITS[name],
            relative_l2_pct=100 * l2 / reference_norm if reference_norm else None,
            absolute_limit=LIMITS[name],
            passed=rmse <= LIMITS[name],
        )
    return report
