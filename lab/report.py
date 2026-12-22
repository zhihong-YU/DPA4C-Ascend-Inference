"""Recompute effective MFU from synchronized global elapsed time. No sum of rank-local rates."""

from pathlib import Path
from collections import defaultdict
import json
import math
import statistics as st


def read(path):
    return json.loads(path.read_text())


def verify_case(info):
    n, f, e = info["n"], info["frames"], info["edges"]
    count = f * (n * (2066134 + 8 * n) - 10) + e * dict(pt=235347, pt2=8167)[info["model"]] - 1
    assert count == info["flops"] and info["atoms"] == n * f and e > 0 and e % 2 == 0
    assert not info["alert_count"] and (n <= 32 or info["cross_edges"] > 0)
    assert n * f == info["tiles"] * 2048 and sum(info["layout"]) == f
    assert info["degree_max"] < n and info["min_distance_A"] >= 0.5


def inspect(folder):
    folder = Path(folder)
    if not (folder / "PASS").is_file():
        raise ValueError(f"Incomplete {folder}")
    config = read(folder / "config.json")
    size = len(config["cards"])
    ranks = [read(folder / f"rank{i}.json") for i in range(size)]
    info = [r["info"] for r in ranks]
    assert len({q["input_sha256"] for q in info}) == size
    assert len({q["output_sha256"] for q in info}) == size
    assert all(r["dynamic_input"] for r in ranks)
    assert all(q["rank"] == config["cards"][i] and q["shard"] == i for i, q in enumerate(info))
    assert (
        len(
            {
                (q["n"], q["case"], q["frames"], q["model_sha256"], q["precision"], q["peak_tf"])
                for q in info
            }
        )
        == 1
    )
    for q in info:
        verify_case(q)
    snapshots = [
        json.loads(line) for line in (folder / "hbm.jsonl").read_text().splitlines() if line.strip()
    ]
    bad = [s for s in snapshots if "error" in s or len(s.get("devices", {})) < size]
    other = sorted(
        {
            (d, proc)
            for s in snapshots
            for d, proc, m in s.get("processes", [])
            if d in config["cards"] and proc != "python"
        }
    )
    p = [{ph["phase"]: ph for ph in r["phases"]} for r in ranks]
    q0 = info[0]
    rows = []
    for j, spec in enumerate(config["phases"]):
        w = spec["world"]
        phases = [rank[j] for rank in p if j in rank]
        step = spec["steps"]
        rep = spec.get("repeat", 1)
        assert len(phases) == w and all(
            len(ph["stamps"]) == step
            and ph["world"] == w
            and ph["host"] == spec.get("host", False)
            and ph["mode"] == spec.get("mode", "sync")
            and ph["repeat"] == rep
            for ph in phases
        )
        times = [t["stamps"] for t in phases]
        assert all(
            all(b > a for a, b in ts) and all(b <= c for (a, b), (c, d) in zip(ts, ts[1:]))
            for ts in times
        )
        first = min(t[0][0] for t in times)
        last = max(t[-1][1] for t in times)
        span = (last - first) / 1e6
        ms = span / (step * rep)
        inner = [
            (max(t[i][1] for t in times) - min(t[i][0] for t in times)) / 1e6 / rep
            for i in range(step)
        ]
        if spec.get("mode", "sync") == "sync":
            assert all(
                max(t[i][1] for t in times) <= min(t[i + 1][0] for t in times)
                for i in range(step - 1)
            )
        critical = [max(t[i][1] - t[i][0] for t in times) / 1.0e6 / rep for i in range(step)]
        flops = sum(q["flops"] for q in info[:w])
        peak = q0["peak_tf"] * w
        mfu = 100 * flops / (ms * peak * 1e9)
        loc = [ph["ms"] for ph in phases]
        rows.append(
            dict(
                phase=j,
                world=w,
                repeat=rep,
                steps=step,
                window=phases[0]["window"],
                mode=phases[0]["mode"],
                host=phases[0]["host"],
                wall_ms=span,
                ms=ms,
                mfu=mfu,
                single_rank_ms=loc,
                critical_ms=st.mean(critical) if spec.get("mode", "sync") == "sync" else None,
                slowest_ms=max(loc),
                mean_ms=st.mean(loc),
                synchronization_ms=ms - max(loc),
                fps=1000 * w * q0["frames"] / ms,
                atoms_s=1000 * w * q0["atoms"] / ms,
                flops=flops,
                p50=st.median(inner) if phases[0]["mode"] == "sync" else None,
                p95=sorted(inner)[math.ceil(step * 0.95) - 1]
                if phases[0]["mode"] == "sync"
                else None,
            )
        )
    grouped = defaultdict(list)
    for s in rows:
        grouped[(s["host"], s["mode"], s["world"], s["repeat"], s["window"])].append(s)
    agg = []
    for (host, mode, w, rep, window), parts in grouped.items():
        steps = sum(s["steps"] for s in parts)
        avg = sum(s["wall_ms"] for s in parts) / (steps * rep)
        flop = parts[0]["flops"]
        mfu = 100 * flop / (w * avg * q0["peak_tf"] * 1.0e9)
        agg.append(
            dict(
                host=host,
                mode=mode,
                world=w,
                repeat=rep,
                window=window,
                rounds=len(parts),
                steps=steps,
                ms=avg,
                wall_batch_ms=avg * rep,
                mfu=mfu,
                low=min(s["mfu"] for s in parts),
                high=max(s["mfu"] for s in parts),
                fps=1000 * w * q0["frames"] / avg,
                atoms_s=1000 * w * q0["atoms"] / avg,
                rank_mean_ms=sum(s["mean_ms"] * s["steps"] for s in parts) / steps,
                slowest_ms=sum(s["slowest_ms"] * s["steps"] for s in parts) / steps,
            )
        )
        if mode == "sync":
            critical = sum(s["critical_ms"] * s["steps"] for s in parts) / steps
            out = agg[-1]
            assert out["rank_mean_ms"] - 1.0e-8 <= critical <= avg + 1.0e-8
            out.update(
                mean_slowest_step_ms=critical,
                imbalance_ms=max(critical - out["rank_mean_ms"], 0.0),
                gap_ms=max(avg - critical, 0.0),
            )
    for s in agg:
        base = next(
            (
                a
                for a in agg
                if a["world"] == 1
                and (a["host"], a["mode"], a["window"]) == (s["host"], s["mode"], s["window"])
            ),
            None,
        )
        if base:
            speed = s["fps"] / base["fps"]
            s.update(
                speedup=speed,
                efficiency=100 * speed / s["world"],
                retention=100 * s["mfu"] / base["mfu"],
            )
    peak_hbm = [
        max(
            (s["devices"][str(i)][1] for s in snapshots if str(i) in s.get("devices", {})),
            default=0,
        )
        for i in config["cards"]
    ]
    free_min = [
        min([v["free"] for v in inf["record"]] + [ph["memory"]["free"] for ph in r["phases"]])
        for inf, r in zip(info, ranks)
    ]
    accuracy = None
    if all("accuracy" in r for r in ranks):
        accuracy = {"frames": sum(r["accuracy"]["frames"] for r in ranks)}
        for key in ("energy", "force", "virial"):
            raw = [r["accuracy"]["errors"][key] for r in ranks]
            se = sum(m["squared_error"] for m in raw)
            sr = sum(m["squared_reference"] for m in raw)
            total = sum(m["count"] for m in raw)
            accuracy[key] = dict(
                rmse=math.sqrt(se / total),
                max_abs=max(m["max_abs"] for m in raw),
                relative=100 * math.sqrt(se / sr) if sr else None,
            )
    return dict(
        name=folder.name,
        case=config["case"],
        cards=config["cards"],
        frames=q0["frames"],
        atoms=q0["atoms"],
        average_degree=st.mean(q["degree_mean"] for q in info),
        max_degree=max(q["degree_max"] for q in info),
        cross_frac=sum(q["cross_edges"] for q in info) / sum(q["edges"] for q in info),
        sampled_hbm_mib=peak_hbm,
        min_free_gib=[x / 2**30 for x in free_min],
        bad_snapshots=len(bad),
        other_processes=other,
        accuracy=accuracy,
        steps=rows,
        summary=agg,
    )


def display(result):
    used = result["sampled_hbm_mib"]
    print(
        result["name"],
        result["atoms"],
        "atoms/card",
        "HBM",
        min(used),
        max(used),
        "degree",
        round(result["average_degree"], 3),
        "max",
        result["max_degree"],
        "other",
        result["other_processes"],
        "incomplete HBM",
        result["bad_snapshots"],
    )
    for s in result["summary"]:
        print(
            "%2d %-10s %6s  %.3f ms   %.4f %%   %.3f Matom/s   %.3fx   %.3f %%"
            % (
                s["world"],
                s["mode"],
                "host" if s["host"] else "device",
                s["ms"],
                s["mfu"],
                s["atoms_s"] / 1e6,
                s.get("speedup", 0),
                s.get("retention", 0),
            )
        )
    if result["accuracy"]:
        print("accuracy", result["accuracy"])


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        display(inspect(name))
