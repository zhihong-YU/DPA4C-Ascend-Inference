"""One CUDA replica, including graph construction, per-frame energy return and EFV checks."""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import torch

from .data import prepare, subset
from .engine import KEYS, Engine


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def fingerprint(arrays):
    h = hashlib.sha256()
    for y in arrays:
        h.update(np.ascontiguousarray(y).tobytes())
    return h.hexdigest()


def call(engine, batches):
    out = [engine(x, z) for x, z in batches]
    if len(out) == 1:
        energy, force, virial = out[0]
    else:
        energy, force, virial = (torch.cat(rows, dim=0) for rows in zip(*out, strict=True))
    return energy.cpu(), force, virial


def sample(outputs, ids):
    pred = {k: v[ids].cpu().numpy() for k, v in zip(KEYS, outputs, strict=True)}
    if not all(bool(torch.isfinite(v).all()) for v in outputs):
        raise ArithmeticError("Non-finite prediction")
    return pred


def validate(data, spec, root):
    from lab.verify import errors

    c = spec["case"]
    fixed = c["kind"] == "fixed"
    name = "BM32" if fixed else spec["tag"].split("_")[0]
    file = root / (name + "-" + c["fmt"] + ".npz")
    with np.load(file, allow_pickle=False) as z:
        if str(z["model_sha256"]) != data["engine"]["model_sha256"]:
            raise ValueError("Reference model mismatch")
        if not fixed and str(z["input_sha256"]) != data["checks"][0]["input_sha256"]:
            raise ValueError("Reference input mismatch")
        return {k: z[k] for k in KEYS}, z["ids"].copy(), errors


def run_rank(rank, script, dest, cpu, common, groups, probe):
    c = script["case"]
    prec = "tf32" if c["prec"] == "hf32" else "fp32"
    fixed = c["kind"] == "fixed"
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    free, total = torch.cuda.mem_get_info()
    if free < 0.90 * total:
        raise RuntimeError("Insufficient idle memory before benchmark")
    engine = Engine(c["fmt"], prec)
    ids, chunks, check = prepare(script, rank, engine)
    first = chunks[0][0]
    x, t = first
    z0 = engine(x[:8], t[:8])
    test = x[:8].clone()
    test[0, 0, 0] += 0.01
    z1 = engine(test, t[:8])
    dynamic = float((z0[1][0] - z1[1][0]).abs().max())
    if not 0 < dynamic < 1e5:
        raise ValueError(("Input sensitivity", dynamic))
    path = dest / f"rank{rank}.json"
    record = dict(
        rank=rank,
        engine=engine.meta,
        checks=check,
        changed_force=dynamic,
        free_start=free,
        total_bytes=total,
        phases=[],
    )
    if rank == 0 and probe:
        nprobe = min(len(x), max(8, 16384 // c["n"]))
        trace = engine.probe(x[:nprobe], t[:nprobe])
        save(dest / "matrix.json", trace)
        if trace["cuda_events"] == 0 or (trace["tf32_kernels"] > 0 and prec == "fp32"):
            raise RuntimeError(("Unexpected kernel mix", trace["tf32_kernels"]))
        record["profiling"] = dict(
            frames=nprobe,
            cuda_events=trace["cuda_events"],
            tf32_kernels=trace["tf32_kernels"],
        )
    if rank == 0:
        expected, select, errors = validate(record, script, cpu)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = {}
    save(path, record)
    common.wait()
    if rank == 0:
        print("READY", script["tag"], prec, "blocks per shard", len(chunks[0]), flush=True)
    for i, phase in enumerate(script["phases"]):
        w = phase["world"]
        if rank < w:
            use = subset(rank, w) if fixed else [rank]
            if use != ids[: len(use)]:
                raise ValueError("Wrong fixed-work assignment")
            batches = [z for group in chunks[: len(use)] for z in group]
            frames = sum(len(a) for a, b in batches)
            if frames != (c["frames"] // w if fixed else c["frames"]):
                raise RuntimeError("Partial work")
            engine.check()
            torch.cuda.reset_peak_memory_stats()
            for _ in range(phase["warmup"]):
                y = call(engine, batches)
            torch.cuda.synchronize()
            stamps = []
            barrier = groups[w]
            for _ in range(phase["steps"]):
                barrier.wait()
                begin = time.perf_counter_ns()
                y = call(engine, batches)
                torch.cuda.synchronize()
                stamps.append((begin, time.perf_counter_ns()))
            barrier.wait()
            engine.check()
            alloc = torch.cuda.max_memory_allocated()
            reserved = torch.cuda.max_memory_reserved()
            idx = np.linspace(0, frames - 1, min(32, frames), dtype=np.int64)
            pred = sample(y, idx)
            drift = 0.0
            if frames in baseline:
                drift = max(float(np.abs(pred[k] - baseline[frames][k]).max()) for k in KEYS)
            else:
                baseline[frames] = pred
            rec = dict(
                index=i,
                world=w,
                shards=use,
                frames=frames,
                chunk_frames=[len(a) for a, _ in batches],
                peak_allocated=alloc,
                peak_reserved=reserved,
                stamps=stamps,
                digest=fingerprint(pred.values()),
                max_replay_abs=drift,
            )
            record["phases"].append(rec)
            if rank == 0:
                if w == 1 or not fixed:
                    sample_pred = sample(y, select)
                    measured = errors(sample_pred, expected, c["n"])
                    rec["errors"] = measured
                    if "validation" not in record:
                        record["validation"] = dict(
                            frame_ids=select.tolist(),
                            errors=measured,
                            ref_digest=fingerprint(expected.values()),
                            prediction_digest=fingerprint(sample_pred.values()),
                        )
                        np.savez(dest / "sample.npz", frame_ids=select, **sample_pred)
                ms = (stamps[-1][1] - stamps[0][0]) / 1e6 / len(stamps)
                print(
                    "PHASE",
                    script["tag"],
                    i,
                    w,
                    round(ms, 3),
                    "ms rank0",
                    round(reserved / 2**30, 2),
                    "GiB",
                    flush=True,
                )
            save(path, record)
        common.wait()
    record["complete"] = True
    save(path, record)
    torch.cuda.synchronize()
