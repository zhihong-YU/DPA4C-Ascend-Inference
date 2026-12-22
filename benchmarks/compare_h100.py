"""Audit paired inference records and regenerate the comparison tables (stdlib only)."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics as stats
from pathlib import Path

if __package__:
    from . import provenance
else:
    import provenance

ROOT = Path(__file__).resolve().parents[1]
DEVICES = (1, 2, 4, 8)
SCHEDULE = (*DEVICES, *reversed(DEVICES))
NPU = {"fp32": 88.27871891699235, "hf32": 159.3713145415425}
GPU = {"fp32": 67.0, "tf32": 494.7}
GPU_MODE = {"fp32": "fp32", "hf32": "tf32"}
WEIGHTS = {
    "pt": "3560f0ff366268c4462b0e06f9a704ef6d84d4edfe9cab411f43850d4e7221c6",
    "pt2": "e785f49a50bfe4e771313546c8e7c8300affb3182449c67b6d4326482791f1dc",
}
FIXTURE = "45498364473923815c4e36491e8eafd11ddee2da9d9cc6cdc764f267c5696d36"
LIMITS = {"energy": 1e-5, "force": 1e-4, "virial": 1e-3}
CASES = (
    "R32",
    "BM32",
    "CM16",
    "BD8",
    "BM64",
    "BD64",
    "BM128",
    "BD128",
    "BM256",
    "BD256",
    "BM512",
    "KD512",
    "BM1024",
    "KD1024",
    "SMt32",
)


def load(path):
    return Path(path).read_text(encoding="utf-8")


def read(path):
    return json.loads(load(path))


def check(ok, what):
    if not ok:
        raise ValueError(str(what))


def close(a, b):
    check(
        math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-10),
        (a, b),
    )


def is_digest(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def logical(fmt, n, f, e):
    check(
        n > 0 and f > 0 and 0 < e <= f * n * (n - 1) and e % 2 == 0,
        "Invalid edge count",
    )
    return f * (n * (2066134 + 8 * n) - 10) + e * {"pt": 235347, "pt2": 8167}[fmt] - 1


PT_COEFF = (1390577, 2065460, 9, 1300626, 9981008291)


def raw_pt_work(n, frames, edges, calls):
    """Logical pre-fusion ATen workload for the upstream uncompressed, charged .pt model."""
    check(
        isinstance(calls, int)
        and 1 <= calls <= frames
        and 0 < edges <= frames * n * (n - 1)
        and edges % 2 == 0,
        "Bad .pt input",
    )
    row = (frames, frames * n, frames * n * n, edges, calls)
    return sum(q * v for q, v in zip(PT_COEFF, row, strict=True))


def fit_trace(profile):
    check(
        all(
            profile.get("upstream_ops", {}).get(k, 0) > 0
            for k in ("deepmd::graph_fitting", "deepmd::graph_fitting_backward")
        ),
        "Missing official .pt CUDA fitting kernels",
    )


def executed(fmt, mode):
    """Compare both TF32-enabled versions against the same dense TF32 peak."""
    check(fmt in WEIGHTS, "Unknown model")
    return GPU_MODE[mode]


def kernel_mode(route):
    # With the official fitter, the compressed benchmark executes no TF32
    # GEMM during steady-state inference. Its comparison still uses 494.7.
    return (
        "fp32"
        if route["fmt"] == "pt2" and route.get("fitter") == "official"
        else route["h100_mode"]
    )


def stats_for(mode, fmt, asc_ms, gpu_ms, flops, frames, n, world, gpu_flops=None):
    check(mode in NPU and fmt in WEIGHTS and world in DEVICES, "Invalid route")
    check(
        all(math.isfinite(x) and x > 0 for x in (asc_ms, gpu_ms, flops, frames, n)),
        "Invalid workload",
    )
    gm = executed(fmt, mode)
    if gpu_flops is None:
        gpu_flops = flops
    check(gpu_flops > 0, "Invalid CUDA work")
    a = 100 * flops / (asc_ms * world * 1e9 * NPU[mode])
    h = 100 * gpu_flops / (gpu_ms * world * 1e9 * GPU[gm])
    common_h = h * flops / gpu_flops
    return dict(
        model=fmt,
        ascend_mode=mode,
        h100_requested=GPU_MODE[mode],
        h100_mode=gm,
        devices=world,
        atoms_per_frame=n,
        frames_per_device=frames // world,
        frames_total=frames,
        atoms_total=n * frames,
        logical_flop=flops,
        h100_logical_flop=gpu_flops,
        ascend_ms=asc_ms,
        h100_ms=gpu_ms,
        ascend_mfu_pct=a,
        h100_mfu_pct=h,
        relative_mfu_pct=100 * a / h,
        h100_common_mfu_pct=common_h,
        common_relative_mfu_pct=100 * a / common_h,
        ascend_frames_s=1000 * frames / asc_ms,
        h100_frames_s=1000 * frames / gpu_ms,
        relative_throughput_pct=100 * gpu_ms / asc_ms,
    )


def window(stamps, w, steps):
    """Global window including inter-step waits, measured on one host's monotonic clock."""
    check(
        len(stamps) == w and steps > 0 and all(len(t) == steps for t in stamps),
        "Step count mismatch",
    )
    for rank in stamps:
        for a, b in rank:
            check(type(a) is int and type(b) is int and 0 <= a < b, "Bad timestamp")
    for k in range(steps - 1):
        check(
            max(t[k][1] for t in stamps) <= min(t[k + 1][0] for t in stamps),
            "Missing step barrier",
        )
    begin = min(t[0][0] for t in stamps)
    finish = max(t[-1][1] for t in stamps)
    return finish - begin


def math_check(route, model):
    fmt, mode = route["fmt"], route["prec"]
    check(
        model["model_sha256"] == WEIGHTS[fmt] and model["fmt"] == fmt,
        "Wrong CUDA model",
    )
    check(
        model["precision"] == route["h100_requested"] == GPU_MODE[mode],
        "Wrong CUDA precision request",
    )
    check(route["h100_mode"] == executed(fmt, mode), "Incorrect peak for measured path")
    check(
        model["upstream"] == "8cfd46e37448feca361ff3427a6c2b514ce5a2bb"
        and model["deepmd"] == "3.2.0",
        "Unexpected DeePMD version",
    )
    check(
        model["entry"] == ("model.forward" if fmt == "pt" else "dpa4c_canonical")
        and model["graph"] == "dense",
        "Unexpected native graph path",
    )
    check(
        model["dp_tf32_infer"] == int(mode == "hf32")
        and model["matmul"] == ("high" if mode == "hf32" else "highest"),
        "Wrong official matmul setting",
    )
    check(model["cuda_infer"] == 2, "Unexpected fusion level")
    check(
        is_digest(model["extension_sha256"])
        and model["extension_sha256"] == route["extension_sha256"],
        "Wrong DeePMD CUDA extension",
    )
    if fmt == "pt2":
        check(
            model["payload_sha256"] == route["payload_sha256"],
            "Compressed model changed",
        )
        check(
            model["charge_spin"] == [0, 1]
            and model["runtime_charge"] == "DeepEval._apply_charge_state"
            and len(model["charge_constants"]) == 4,
            "Default charge/spin handling changed",
        )
        check(
            is_digest(model["cuda_package_sha256"])
            and model["cuda_package_sha256"] == route["cuda_package_sha256"],
            "Missing CUDA package fingerprint",
        )
    else:
        check(
            model["parameter_count"] == 2188865 and model["parameter_dtypes"] == ["torch.float32"],
            "Unexpected .pt parameters",
        )


def trace_check(mode, profile):
    check(
        0 <= profile["tf32_kernels"] <= profile["cuda_events"] and profile["cuda_events"] > 0,
        "Empty CUDA probe",
    )
    kernels = profile["matrix"]
    check(
        sum(kernels.values()) > 0 and all(isinstance(v, int) and v > 0 for v in kernels.values()),
        "Missing matrix kernels",
    )
    check(
        profile["tf32_kernels"] == sum(v for k, v in kernels.items() if "tf32" in k.lower()),
        "Wrong kernel count",
    )
    check((profile["tf32_kernels"] > 0) == (mode == "tf32"), "Unexpected CUDA matrix path")


def spec_check(route, spec):
    c = spec["case"]
    fmt = route["fmt"]
    check((c["prec"], c["fmt"]) == (route["prec"], fmt), "Inconsistent branch config")
    fixed = c["kind"] == "fixed"
    check(c["kind"] in ("fixed", "per_device"), "Unknown scaling mode")
    check(len(spec["ref"]) == (16 if fixed else 8), "Unexpected number of shards")
    n, f = c["n"], c["frames"]
    if fixed:
        check(
            f == 55296 and n == 32 and sum(c["partition"]) * 2048 * 16 == f * n,
            "Fixed frame set changed",
        )
    else:
        check(c["tiles"] * 2048 == n * f, "Missing full frames")
    hashes = set()
    for q in spec["ref"]:
        digest = q["input_sha256"]
        check(is_digest(digest) and digest not in hashes, "Repeated or invalid input")
        hashes.add(digest)
        check(
            q["flops"] == logical(fmt, n, f // 16 if fixed else f, q["edges"]),
            "Logical FLOP mismatch",
        )
    check(tuple(x["world"] for x in spec["phases"]) == SCHEDULE, "Invalid device order")
    check(
        all(x["warmup"] >= 1 and x["steps"] >= 1 for x in spec["phases"]),
        "Invalid timing plan",
    )
    if c["case"] == "molecule" and n == 32 and f == 6144:
        check(
            spec["ref"][0]["input_sha256"] == FIXTURE and spec["ref"][0]["edges"] == 4735208,
            "Wrong standard input",
        )


def paired_widths(route, name):
    """Retain only the device counts actually run with the patched extension."""
    reduced = route.get("fitter") == "tf32" and name in route.get("four_device_cases", ())
    return DEVICES[:3] if reduced else DEVICES


def paired_results(route, spec, official, measured, rows):
    """Match original measurements to the same active ranks and windows."""
    check(official["ascend"] == measured["ascend"], "Mismatched Ascend records")
    name = measured["name"]
    widths = paired_widths(route, name)
    count = 16 if spec["case"]["kind"] == "fixed" else widths[-1]
    check(
        official["h100"]["checked_inputs"][:count] == measured["h100"]["checked_inputs"],
        "Mismatched GPU inputs",
    )
    base = dict(route, fitter="official", extension_sha256=route["official_sha256"])
    reference = sync_rows(base, spec, official)
    check(tuple(row["devices"] for row in rows) == widths, "Missing matched GPU count")
    return [fit_row(name, a, b) for a, b in zip(reference[: len(widths)], rows, strict=True)]


def sync_rows(route, spec, record):
    spec_check(route, spec)
    c = spec["case"]
    fmt, mode = c["fmt"], c["prec"]
    fixed = c["kind"] == "fixed"
    name = record["name"]
    check(spec["tag"].rsplit("_", 1)[0] == name, "Mismatched benchmark names")
    check(
        record["ascend"]["model_sha256"] == WEIGHTS[fmt] and record["ascend"]["precision"] == mode,
        "Wrong Ascend model or precision",
    )
    math_check(route, record["h100"]["engine"])
    if name in ("R32", "BM32"):
        trace_check(kernel_mode(route), record["h100"]["profile"])
        if fmt == "pt":
            fit_trace(record["h100"]["profile"])
    widths = paired_widths(route, name)
    if route.get("fitter") == "tf32" and "four_device_cases" in route:
        check(record["h100"]["devices"] == list(range(widths[-1])), "Different GPU allocation")
    span = {platform: {w: [] for w in widths} for platform in ("ascend", "h100")}
    chunk_counts = {}
    divisions = (
        (2 if fixed else math.ceil(max(x["edges"] for x in spec["ref"]) / 1_650_000))
        if fmt == "pt"
        else 1
    )
    unit = c["frames"] // (16 if fixed else 1)
    sizes = [unit // divisions + int(j < unit % divisions) for j in range(divisions)]
    for platform in span:
        rec = record[platform]
        if platform == "ascend":
            check(
                rec["checked_inputs"] == spec["ref"],
                f"{name} input/count mismatch: {platform}",
            )
        else:
            # Preserve both native cutoff decisions, including pairs close to 6 Å.
            inputs = spec["ref"] if fixed else spec["ref"][: widths[-1]]
            for q, x in zip(rec["checked_inputs"], inputs, strict=True):
                check(q["input_sha256"] == x["input_sha256"], "Input SHA-256 mismatch")
                check(
                    abs(q["edges"] - x["edges"]) <= max(8, x["edges"] * 1e-5),
                    "Unexpected edge discrepancy",
                )
                check(
                    q["flops"]
                    == logical(
                        fmt,
                        c["n"],
                        c["frames"] // 16 if fixed else c["frames"],
                        q["edges"],
                    ),
                    "CUDA logical FLOP mismatch",
                )
        plan = spec["phases"]
        if platform == "h100":
            plan = [phase for phase in plan if phase["world"] in widths]
        for phase, expected in zip(rec["phases"], plan, strict=True):
            check(
                phase["world"] == expected["world"]
                and (platform == "ascend" or all(phase[k] == v for k, v in expected.items())),
                "Timing plan changed",
            )
            w = phase["world"]
            if fixed:
                ids = [j for chunk in phase["shards"] for j in chunk]
                check(
                    sorted(ids) == list(range(16))
                    and len(phase["shards"]) == w
                    and all(len(x) == 16 // w for x in phase["shards"]),
                    "Fixed-work shard mismatch",
                )
            else:
                check(
                    phase["shards"] == [[i] for i in range(w)],
                    "Independent shard mismatch",
                )
            if platform == "h100":
                chunks = phase["chunk_frames"]
                check(
                    chunks == [sizes * (16 // w if fixed else 1) for _ in range(w)],
                    "Unexpected model invocation sizes",
                )
                chunk_counts[w] = sum(map(len, chunks))
                check(
                    len(chunks) == w
                    and all(
                        min(z) > 0 and sum(z) == (c["frames"] // w if fixed else c["frames"])
                        for z in chunks
                    ),
                    "CUDA partial work",
                )
            dt = window(phase["times_ns"], w, phase["steps"])
            if w in widths:
                span[platform][w].append((dt, phase["steps"]))
    rows = []
    for w in widths:
        active = spec["ref"] if fixed else spec["ref"][:w]
        edges = sum(x["edges"] for x in active)
        gpu_active = record["h100"]["checked_inputs"][: len(active)]
        gpu_edges = sum(q["edges"] for q in gpu_active)
        total = c["frames"] * (1 if fixed else w)
        flops = logical(fmt, c["n"], total, edges) if fixed else sum(q["flops"] for q in active)
        gpu_flops = (
            logical(fmt, c["n"], total, gpu_edges) if fixed else sum(q["flops"] for q in gpu_active)
        )
        if fmt == "pt":
            gpu_flops = raw_pt_work(c["n"], total, gpu_edges, chunk_counts[w])
        times = {}
        for platform in span:
            parts = span[platform][w]
            check(
                len(parts) == 2 and parts[0][1] == parts[1][1],
                "Expected two equal windows",
            )
            times[platform] = sum(x[0] for x in parts) / sum(x[1] for x in parts) / 1e6
        row = dict(
            case=name,
            scaling=c["kind"],
            structure=c["case"],
            directed_edges=edges,
            h100_directed_edges=gpu_edges,
            h100_model_calls=chunk_counts[w],
            warmup=next(p["warmup"] for p in spec["phases"] if p["world"] == w),
            steps_per_window=span["h100"][w][0][1],
            ascend_warmup=next(p["warmup"] for p in record["ascend"]["phases"] if p["world"] == w),
            ascend_steps_per_window=span["ascend"][w][0][1],
            windows=2,
        )
        row.update(
            stats_for(
                mode,
                fmt,
                times["ascend"],
                times["h100"],
                flops,
                total,
                c["n"],
                w,
                gpu_flops,
            )
        )
        for platform in ("ascend", "h100"):
            peaks = [
                v
                for phase in record[platform]["phases"]
                if phase["world"] == w
                for v in phase.get("peak_reserved_bytes", [])
            ]
            if platform == "ascend" and fixed:
                check(not peaks, "No comparable allocator reading for this series")
                row["ascend_peak_reserved_gib"] = ""
            else:
                check(
                    len(peaks) == w * 2 and all(isinstance(p, int) and p > 0 for p in peaks),
                    "Invalid memory sample",
                )
                row[platform + "_peak_reserved_gib"] = max(peaks) / (2**30)
        base = rows[0] if rows else row
        for platform in span:
            key = platform + "_mfu_pct"
            row[platform + "_retained_pct"] = 100 * row[key] / base[key]
            row[platform + "_speedup"] = row[platform + "_frames_s"] / base[platform + "_frames_s"]
            for i, (dt, count) in enumerate(span[platform][w], 1):
                row[f"{platform}_window_{i}_ms"] = dt / count / 1e6
        rows.append(row)
    return rows


def validate_accuracy(values, n, frames):
    check(set(values) == set(LIMITS), "Incomplete EFV output")
    for k, m in values.items():
        size = frames * {"energy": 1, "force": 3 * n, "virial": 9}[k]
        check(
            m["count"] == size and m["squared_reference"] > 0 and m["squared_error"] >= 0,
            "Wrong output shape",
        )
        close(m["rmse"], math.sqrt(m["squared_error"] / size))
        close(
            m["relative_l2_pct"],
            100 * math.sqrt(m["squared_error"] / m["squared_reference"]),
        )
        check(
            m["passed"] == (m["rmse"] <= LIMITS[k]) and m["limit"] == LIMITS[k],
            "Incorrect RMSE verdict",
        )
        check(
            m["rmse"] <= m["max_abs"] + 1e-16 and math.isfinite(m["max_abs"]),
            "Wrong maximum error",
        )


def standard(route, record):
    mode, fmt = route["prec"], route["fmt"]
    base_steps = 600 if fmt == "pt" else 1200
    f = logical(fmt, 32, 6144, 4735208)
    math_check(route, record["engine"])
    trace_check(kernel_mode(route), record["profile"])
    calls = 3 if fmt == "pt" else 1
    if fmt == "pt":
        fit_trace(record["profile"])
    gpu_flops = raw_pt_work(32, 6144, 4735208, calls) if fmt == "pt" else f
    all_runs = []
    mean = {}
    for platform, prec in (("ascend", mode), ("h100", GPU_MODE[mode])):
        warmup, steps = (18, 75) if platform == "h100" and fmt == "pt" else (60, base_steps)
        measured = record[platform]
        arithmetic = mode if platform == "ascend" else executed(fmt, mode)
        peak = (NPU if platform == "ascend" else GPU)[arithmetic]
        check(
            len(measured) == 8 and len(set((s["slot"], s["trial"]) for s in measured)) == 8,
            "Expected eight independent single-device runs",
        )
        check(
            sorted(s["slot"] for s in measured) == [0, 0, 1, 1, 2, 2, 3, 3],
            "Expected four devices per route",
        )
        group = []
        for trial in measured:
            check(
                trial["model_sha256"] == WEIGHTS[fmt] and trial["precision"] == prec,
                "Wrong model or precision",
            )
            check(
                trial["input_sha256"] == FIXTURE
                and trial["edges"] == 4735208
                and trial["flops"] == f,
                "Wrong standard work",
            )
            check(is_digest(trial["output_sha256"]), "Missing output fingerprint")
            if platform == "h100":
                check(
                    trial["chunk_frames"] == [6144 // calls] * calls,
                    "Unexpected standard model invocations",
                )
            numerator = gpu_flops if platform == "h100" else f
            ns = trial["duration_ns"]
            check(
                trial["warmup"] == warmup
                and len(ns) == steps
                and all(type(t) is int and t > 0 for t in ns),
                "Wrong single-device timing",
            )
            ms = stats.mean(ns) * 1e-6
            group.append(
                dict(
                    platform=platform,
                    requested=prec,
                    mode=arithmetic,
                    slot=trial["slot"],
                    trial=trial["trial"],
                    warmup=warmup,
                    steps=steps,
                    ms=ms,
                    frames_s=6144000 / ms,
                    logical_flop=numerator,
                    mfu_pct=100 * numerator / (ms * peak * 1e9),
                    peak_tflops=peak,
                )
            )
        all_runs.extend(group)
        mean[platform] = {
            k: stats.mean(row[k] for row in group) for k in ("ms", "mfu_pct", "frames_s")
        }
    a, b = mean["ascend"], mean["h100"]
    result = stats_for(mode, fmt, a["ms"], b["ms"], f, 6144, 32, 1, gpu_flops)
    result["h100_model_calls"] = calls
    # Match the standalone release: average the eight observations of each metric.
    for platform, values in mean.items():
        result.update({platform + "_" + k: v for k, v in values.items()})
    result.update(
        relative_mfu_pct=100 * a["mfu_pct"] / b["mfu_pct"],
        h100_common_mfu_pct=b["mfu_pct"] * f / gpu_flops,
        common_relative_mfu_pct=100 * a["mfu_pct"] * gpu_flops / (b["mfu_pct"] * f),
        relative_throughput_pct=100 * a["frames_s"] / b["frames_s"],
    )
    acc = record["accuracy"]
    check(is_digest(acc["cpu_sha256"]), "Missing CPU fingerprint")
    for platform in ("ascend", "h100"):
        check(
            record[platform][0]["output_sha256"] == acc[platform]["output_sha256"],
            "Wrong validation output",
        )
        validate_accuracy(acc[platform]["errors"], 32, 6144)
        if mode == "hf32":
            validate_accuracy(acc[platform]["vs_fp32"], 32, 6144)
    for k in LIMITS:
        close(
            acc["ascend"]["errors"][k]["squared_reference"],
            acc["h100"]["errors"][k]["squared_reference"],
        )
    return result, all_runs


def dense_peaks(route, records):
    answer = {}
    for platform, mode in (("ascend", route["prec"]), ("h100", route["h100_mode"])):
        entries = records[platform]
        check(
            len(entries) == 24
            and sorted(d["n"] for d in entries) == [4096] * 8 + [6144] * 8 + [8192] * 8,
            "Missing GEMM observations",
        )
        for d in entries:
            check(d["precision"] == mode and d["ms"] > 0, "Wrong GEMM mode")
            close(d["tflops"], 2 * d["n"] ** 3 / (d["ms"] * 1e9))
        answer[platform] = max(d["tflops"] for d in entries)
    close(answer["ascend"], NPU[route["prec"]])
    return answer


def format_csv(rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k: format(x, ".12g") if isinstance(x, float) else x for k, x in row.items()})
    return out.getvalue()


def check_optimization(route, data, coverage):
    check(
        data["input_sha256"] == coverage["input_sha256"] == FIXTURE,
        "Wrong optimization inputs",
    )
    check(
        coverage["model_sha256"] == WEIGHTS[route["fmt"]]
        and coverage["precision"] == route["prec"],
        "Wrong profile",
    )
    close(coverage["coverage_pct"], 100 * coverage["hits"] / coverage["calls"])
    close(coverage["task_pct"], 100 * coverage["task_hits"] / coverage["tasks"])
    check(
        len(data["runs"]) == 8 and sum(x["increasing_order"] for x in data["runs"]) == 4,
        "Optimization controls incomplete",
    )
    last = None
    for i, s in enumerate(data["summary"]):
        values = [r["ms"][i] for r in data["runs"]]
        close(stats.mean(values), s["mean_ms"])
        if last is not None:
            close(stats.mean(last) - stats.mean(values), s["saved_ms"])
            check(
                s["faster_runs"] == sum(a > b for a, b in zip(last, values, strict=True)),
                "Wrong pair count",
            )
        last = values


def control_rows(route, records, primary):
    """Unmodified NumPy interface, not used as device-only MFU."""
    check(len(records) == 2, "Expected two independent DeepPot.eval checks")
    table = []
    for idx, rec in enumerate(records):
        check(idx == rec["slot"] and rec["interface"] == "DeepPot.eval", "Wrong control")
        check(
            rec["input_sha256"] == FIXTURE and rec["fmt"] == route["fmt"],
            "Wrong public API inputs",
        )
        check(rec["requested"] == route["h100_requested"], "Wrong public API math policy")
        check(
            rec["model_sha256"] == route["model_sha256"]
            and rec["artifact_sha256"] == route.get("cuda_package_sha256", route["model_sha256"]),
            "Wrong public API model",
        )
        check(
            rec["chunk_frames"] == ([2048] * 3 if route["fmt"] == "pt" else [6144]),
            "Missing frames",
        )
        check(
            rec["device_output_sha256"] == primary["h100"][0]["output_sha256"]
            and is_digest(rec["output_sha256"]),
            "Wrong output pair",
        )
        check(
            rec["steps"] == len(rec["duration_ns"]) == 24
            and rec["warmup"] == 5
            and min(rec["duration_ns"]) > 0,
            "Bad host timing",
        )
        check(
            rec["profile"]["frames"] == 512
            and 0 <= rec["profile"]["tf32_kernels"] <= rec["profile"]["cuda_events"]
            and rec["profile"]["cuda_events"] > 0,
            "Bad host probe",
        )
        if route["fmt"] == "pt":
            fit_trace(rec["profile"])
        if route.get("fitter") == "tf32":
            check(
                rec["profile"]["tf32_kernels"] > 0, "No TF32 matrix kernels in the public API probe"
            )
        if route["fmt"] == "pt" or route.get("fitter") == "tf32":
            check(
                rec["cuda_infer"] == 2 and rec["extension_sha256"] == route["extension_sha256"],
                "API control used another library",
            )
        validate_accuracy(rec["vs_device"], 32, 6144)
        table.append(
            dict(
                slot=idx,
                entry=rec["interface"],
                requested=rec["requested"],
                warmup=5,
                steps=24,
                frames=6144,
                ms=stats.mean(rec["duration_ns"]) * 1e-6,
                tf32_kernels=rec["profile"]["tf32_kernels"],
                **{k + "_rel_pct": rec["vs_device"][k]["relative_l2_pct"] for k in LIMITS},
            )
        )
    return table


def audit(root=ROOT):
    folder = root / "benchmarks" / "evidence"
    route = read(root / "configs" / "route.json")
    fmt, prec = route["fmt"], route["prec"]
    weights = read(folder / "weights.json")
    param = weights["parameters"]
    check(
        weights["weights"] == WEIGHTS
        and param["values"] == 2188865
        and param["matched"] == param["n_pt"] == param["n_pt2"] == 23
        and param["pt_sha256"]
        == param["pt2_sha256"]
        == param["matched_sha256"]
        == "f241d3752b74228513c47d9b5a0f8a5c4532a2535cad8e1c72a91a37e433572f",
        "Different learned parameters",
    )
    buf = weights["buffers"]
    check(
        buf["matched"] == buf["n_pt"] == 15
        and buf["n_pt2"] == 28
        and buf["values"] == 16960
        and buf["pt_sha256"] == buf["matched_sha256"],
        "Different shared buffers",
    )
    if fmt == "pt2":
        check(weights["payload"] == route["payload_sha256"], "Compressed metadata changed")
    ledger = read(folder / "flops.json")
    check(
        ledger["coeff"] == [-10, 2066134, 8, 235347 if fmt == "pt" else 8167, -1],
        "Unexpected FLOP ledger",
    )
    check(
        [sum(v) for v in zip(*ledger["by_op"].values(), strict=True)] == ledger["coeff"],
        "FLOP detail mismatch",
    )
    for inputs, total in ledger["probes"]:
        check(
            sum(x * y for x, y in zip(inputs, ledger["coeff"], strict=True)) == total,
            "FLOP probe mismatch",
        )
    primary = read(folder / "standard.json")
    check_optimization(route, read(folder / "optimization.json"), read(folder / "coverage.json"))
    single, obs = standard(route, primary)
    source = read(folder / "upstream.json")
    provenance.source(source, primary, root)
    if fmt == "pt":
        provenance.raw_ledger(read(folder / "h100_flops.json"), route, PT_COEFF, FIXTURE)
    peaks = dense_peaks(route, read(folder / "gemm.json"))
    single["h100_gemm_tflops"] = peaks["h100"]
    single["h100_mfu_measured_pct"] = (
        single["h100_mfu_pct"] * GPU[executed(fmt, prec)] / peaks["h100"]
    )
    single["relative_mfu_measured_pct"] = (
        100 * single["ascend_mfu_pct"] / single["h100_mfu_measured_pct"]
    )
    runs = []
    cases = route["cases"]
    check(
        cases and cases == [x for x in CASES if x in cases] and cases[0] == "R32",
        "Invalid case list",
    )
    if "four_device_cases" in route:
        reduced = route["four_device_cases"]
        check(
            prec == "hf32"
            and reduced
            == [key for key in cases if key in reduced and key not in ("R32", "BM32", "SMt32")],
            "Invalid four-device run list",
        )
    for name in cases:
        spec = read(root / "configs" / "h100" / (name + ".json"))
        ref = read(root / "configs" / "ascend" / (name + ".json"))
        local = ref["case"]
        check(
            all(spec["case"][k] == v for k, v in local.items()),
            "NPU input parameters changed",
        )
        if "worlds" in ref:
            schedule = [
                dict(world=w, warmup=ref["warmup"], steps=ref["steps"][str(w)])
                for w in ref["worlds"]
                if w <= 8
            ]
        else:
            schedule = [
                {k: p[k] for k in ("world", "warmup", "steps")}
                for p in ref["phases"]
                if p["world"] <= 8 and not p.get("host") and p.get("mode", "sync") == "sync"
            ]
        record = read(folder / (name + ".json"))
        check(
            schedule
            == [
                {k: p[k] for k in ("world", "warmup", "steps")} for p in record["ascend"]["phases"]
            ],
            "Ascend schedule changed",
        )
        if fmt == "pt2":
            check(schedule == spec["phases"], "Timing schedules differ")
        check(
            record["h100"]["engine"] == primary["engine"],
            "Backend changed between cases",
        )
        rows = sync_rows(route, spec, record)
        runs.extend(rows)
    tables = {"standard.csv": [single], "observations.csv": obs, "scaling.csv": runs}
    tables["public_api.csv"] = control_rows(route, read(folder / "public_api.json"), primary)
    if prec == "hf32":
        import_dir = root / "benchmarks" / "official"
        check(route.get("fitter") == "tf32" and "tf32_fit" in source, "Missing TF32 fitting build")
        check(
            route["official_sha256"] == source["rebuild"]["tested"]["sha256"],
            "Reference build mismatch",
        )
        base = dict(route, fitter="official", extension_sha256=route["official_sha256"])
        original = read(import_dir / "standard.json")
        check(
            original["engine"]
            == dict(primary["engine"], extension_sha256=base["extension_sha256"]),
            "Different engine or export",
        )
        check(
            [r["device"] for r in primary["h100"]]
            == [d for d in (range(4) if fmt == "pt" else range(4, 8)) for _ in range(2)],
            "Unexpected H100 allocation",
        )
        check(primary["profile"]["frames"] == original["profile"]["frames"], "Different probe size")
        check(
            primary["profile"]["tf32_kernels"] > original["profile"]["tf32_kernels"],
            "Fitter probe does not show additional TF32 calls",
        )
        check(
            original["ascend"] == primary["ascend"]
            and original["accuracy"]["cpu_sha256"] == primary["accuracy"]["cpu_sha256"],
            "Different Ascend or CPU output",
        )
        check(
            primary["accuracy"]["h100"]["official_output_sha256"]
            == original["accuracy"]["h100"]["output_sha256"],
            "Reference output mismatch",
        )
        validate_accuracy(primary["accuracy"]["h100"]["vs_official"], 32, 6144)
        before, _ = standard(base, original)
        control_rows(base, read(import_dir / "public_api.json"), original)
        summary = [fit_row("standard", before, single)]
        for name in cases:
            ref_record = read(import_dir / (name + ".json"))
            measured = read(folder / (name + ".json"))
            check(ref_record["h100"]["engine"] == original["engine"], "Reference engine changed")
            spec = read(root / "configs/h100" / (name + ".json"))
            new_rows = [row for row in runs if row["case"] == name]
            summary.extend(paired_results(route, spec, ref_record, measured, new_rows))
        tables["fitter_comparison.csv"] = summary
    return tables


def fit_row(name, official, patched):
    for key in (
        "devices",
        "atoms_per_frame",
        "frames_total",
        "h100_model_calls",
        "h100_logical_flop",
        "ascend_ms",
        "ascend_mfu_pct",
    ):
        check(official[key] == patched[key], "Change in work or reference between runs")
    return dict(
        case=name,
        devices=patched["devices"],
        atoms_per_frame=patched["atoms_per_frame"],
        frames_total=patched["frames_total"],
        h100_logical_flop=patched["h100_logical_flop"],
        peak_tflops=GPU["tf32"],
        official_ms=official["h100_ms"],
        tf32_fit_ms=patched["h100_ms"],
        saved_ms=official["h100_ms"] - patched["h100_ms"],
        throughput_gain_pct=100 * (official["h100_ms"] / patched["h100_ms"] - 1),
        official_mfu_at_tf32_peak_pct=official["h100_mfu_pct"],
        tf32_fit_mfu_pct=patched["h100_mfu_pct"],
        mfu_delta_pp=patched["h100_mfu_pct"] - official["h100_mfu_pct"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", type=Path, help="Write freshly calculated tables to a new directory"
    )
    args = parser.parse_args()
    tables = audit()
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
    for filename, rows in tables.items():
        data = format_csv(rows)
        if args.export:
            (args.export / filename).write_text(data, encoding="utf-8")
        else:
            check(
                data == load(ROOT / "benchmarks" / filename),
                f"{filename} differs from the recorded evidence",
            )
    r = tables["standard.csv"][0]
    print(
        "Standalone MFU: %.3f%% / %.3f%%, relative MFU %.2f%%, relative throughput %.2f%%"
        % (
            r["ascend_mfu_pct"],
            r["h100_mfu_pct"],
            r["relative_mfu_pct"],
            r["relative_throughput_pct"],
        )
    )
    print(
        f"Verified {len(tables['observations.csv'])} independent measurements and {len(tables['scaling.csv'])} paired scaling rows."
    )


if __name__ == "__main__":
    main()
