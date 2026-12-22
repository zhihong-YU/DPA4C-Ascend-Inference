"""Strong scaling on 16 equal shards. Same real frames, IDs and outputs at each card count."""

from pathlib import Path
import json
import multiprocessing as mp
import time
import argparse
import threading
import os
import traceback

from .group import watch, save


def subset(rank, world, chunks=16):
    if world not in (1, 2, 4, 8, 16) or rank >= world:
        raise ValueError((rank, world))
    # Splitting every existing interval into two halves keeps its left half on the same device.
    start = int(f"{rank:04b}"[::-1], 2)
    return list(range(start, start + chunks // world))


def construct(case, rank):
    import torch
    import torch_npu  # noqa: F401
    from dpa4c_ascend import Predictor
    from dpa4c_ascend.data import digest
    from dpa4c_ascend.metrics import ARTIFACTS, sha256, PEAK_TFLOPS

    torch.npu.set_device(rank)
    from .graph import WorkGraph
    from .cases import make, neighbors, work

    torch.set_num_threads(4)
    fmt, prec = case["fmt"], case["prec"]
    p = Predictor(os.environ[fmt.upper()], prec, rank)
    if torch.npu.mem_get_info()[0] < 58 * 2**30:
        raise RuntimeError("insufficient free HBM")
    assert sha256(p.path) == ARTIFACTS[fmt]
    n = case["n"]
    # Aligned to 2048 atoms. Both formats have 16 identical dispatch units.
    unit = case["partition"]
    frames = sum(unit) * 2048 // n
    global_x, global_z, _ = make(case["case"], n, frames * 16, 0, p.elements)
    chunks = subset(rank, 1 << rank.bit_length())
    fr = slice(chunks[0] * frames, (chunks[-1] + 1) * frames)
    x, z = global_x[fr], global_z[fr]
    items = []
    for i, index in enumerate(chunks):
        sl = slice(i * frames, (i + 1) * frames)
        edges = neighbors(x[sl])["edges"]
        items.append(
            dict(
                index=index,
                input=digest(x[sl], z[sl]),
                edges=edges,
                flops=work(fmt, n, frames, edges),
            )
        )
    args = p._tensors(x, z)
    sizes = [q * 2048 // n for q in unit] * len(items)
    variant = case.get("variant", "auto")
    if n > 1024 or variant.startswith("lattice"):
        raise ValueError("Fixed-work strong scaling requires independently replayable frame groups")
    g = WorkGraph(p, *args[:2], window=case.get("window", 0), variant=variant, sizes=sizes)
    return p, g, args, items, frames, PEAK_TFLOPS[prec]


def replay(g, args, branches, frames):
    import torch

    x, z, bias = args
    n = frames * g.n
    g.x[:frames].copy_(x[:frames], non_blocking=True)
    g.types[:n].copy_(z[:n], non_blocking=True)
    main = torch.npu.current_stream()
    for first in range(0, branches, g.group):
        waves = g.work[first : min(first + g.group, branches)]
        for stream, graph in waves:
            stream.wait_stream(main)
            with torch.npu.stream(stream):
                graph.replay()
        for stream, _ in waves:
            main.wait_stream(stream)
    # Inactive suffixes are excluded from both the graph and all readbacks.
    g.pinned[:n].copy_(g.results[:n], non_blocking=True)
    counter = slice(g.atoms, g.atoms + branches)
    alerts = slice(g.offset, g.offset + g.checks * n // 16)
    g.pinned[counter].copy_(g.results[counter], non_blocking=True)
    g.pinned[alerts].copy_(g.results[alerts], non_blocking=True)
    main.synchronize()
    buf = g.scratch[:n]
    buf.copy_(g.pinned[:n].view(-1, 1))
    if g.params.head_bias is not None:
        buf.add_(g.params.head_bias)
    buf.add_(bias[:n])
    energy = buf.view(frames, g.n).sum(1)
    counts = g.pinned[counter].view(torch.int32).tolist()
    return (
        {"energy": energy, "force": g.force[:frames], "virial": g.virial[:frames]},
        counts,
        g.pinned[alerts],
    )


def checked(y, counts, alerts, npart, items, f):
    from dpa4c_ascend.benchmark import output_digest, _outputs

    assert not (alerts > 0).any()
    for i, item in enumerate(items):
        sl = slice(i * f, (i + 1) * f)
        sign = output_digest(_outputs({k: v[sl] for k, v in y.items()}))
        assert sum(counts[i * npart : (i + 1) * npart]) == item["edges"]
        if sign != item.setdefault("output", sign):
            raise RuntimeError("Unstable prediction in strong scaling")
    return [x["index"] for x in items]


def run_rank(rank, folder, cfg, common, groups):
    try:
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, cpus[rank * 40 : rank * 40 + 32] or cpus)
        p, g, args, items, f, peak = construct(cfg["case"], rank)
        import torch

        n = len(cfg["case"]["partition"])
        path = folder / f"rank{rank}.json"
        record = dict(
            rank=rank,
            items=items,
            peak=peak,
            frames_per_unit=f,
            free=g.sample_memory()["free"],
            n=g.n,
            phases=[],
        )
        print("READY", rank, len(items), record["free"] / 2**30, flush=True)
        common.wait()
        for i, w in enumerate(cfg["worlds"]):
            if rank == 0:
                print("PHASE", i, "x", w, flush=True)
            if rank < w:
                ids = subset(rank, w)
                count = len(ids)
                keep = items[:count]
                assert ids == [s["index"] for s in keep]
                active = (g, args, count * n, f * count)
                warm = cfg["warmup"]
                steps = cfg["steps"][str(w)]
                for _ in range(warm):
                    out = replay(*active)
                checked(*out, n, keep, f)
                stamps = []
                for step in range(steps):
                    groups[w].wait()
                    begin = time.perf_counter_ns()
                    out = replay(*active)
                    torch.npu.synchronize()
                    stamps.append((begin, time.perf_counter_ns()))
                groups[w].wait()
                checked(*out, n, keep, f)
                record["phases"].append(dict(i=i, world=w, ids=ids, stamps=stamps))
                save(path, record)
                if rank == 0:
                    print("SCORE", w, (stamps[-1][1] - stamps[0][0]) / 1e6 / steps, flush=True)
            common.wait()
        if rank == 0:
            print("DONE", folder.name, flush=True)
    except BaseException:
        (folder / f"rank{rank}.err").write_text(traceback.format_exc())
        for b in [common, *groups.values()]:
            try:
                b.abort()
            except Exception:
                pass
        raise


def summarize(folder):
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    devices = max(config["worlds"])
    ranks = [json.loads((folder / f"rank{i}.json").read_text()) for i in range(devices)]
    root = ranks[0]
    assert len(root["items"]) == 16 and len({s["input"] for s in root["items"]}) == 16
    assert [c["index"] for c in root["items"]] == list(range(16))
    assert [q["rank"] for q in ranks] == list(range(devices))
    assert all(
        (q["n"], q["peak"], q["frames_per_unit"])
        == (root["n"], root["peak"], root["frames_per_unit"])
        for q in ranks
    )
    assert root["frames_per_unit"] * root["n"] == sum(config["case"]["partition"]) * 2048
    assert {w for w in (1, 2, 4, 8, 16) if w <= devices} == set(config["worlds"])
    cols = root["items"]
    for r in ranks:
        assert [x["index"] for x in r["items"]] == subset(r["rank"], 1 << r["rank"].bit_length())
        for elem in r["items"]:
            assert cols[elem["index"]] == elem
            e = elem["edges"]
            n, f = root["n"], root["frames_per_unit"]
            slope = {"pt": 235347, "pt2": 8167}[config["case"]["fmt"]]
            assert elem["flops"] == f * (n * (2066134 + 8 * n) - 10) + e * slope - 1
    f = root["frames_per_unit"] * 16
    flops = sum(c["flops"] for c in cols) + 15
    ns = {}
    for i, w in enumerate(config["worlds"]):
        active = [next(p for p in r["phases"] if p["i"] == i) for r in ranks[:w]]
        assert sorted(j for row in active for j in row["ids"]) == list(range(16))
        stamps = [row["stamps"] for row in active]
        steps = config["steps"][str(w)]
        assert all(p["world"] == w and p["ids"] == subset(rank, w) for rank, p in enumerate(active))
        assert all(len(t) == steps and all(b > a for a, b in t) for t in stamps)
        assert all(
            max(t[j][1] for t in stamps) <= min(t[j + 1][0] for t in stamps)
            for j in range(steps - 1)
        )
        ms = (max(t[-1][1] for t in stamps) - min(t[0][0] for t in stamps)) / 1.0e6 / steps
        ns.setdefault(w, []).append(ms)
    rows = []
    base = sum(ns[1]) / len(ns[1])
    for w in sorted(ns):
        ms = sum(ns[w]) / len(ns[w])
        rows.append(
            dict(
                world=w,
                ms=ms,
                replicates=ns[w],
                atoms_s=f * root["n"] * 1e3 / ms,
                mfu=100 * flops / (root["peak"] * w * ms * 1e9),
                speedup=base / ms,
                efficiency=base / ms * 100 / w,
            )
        )
    return dict(
        global_frames=f,
        atoms=f * root["n"],
        flops=flops,
        edges=sum(x["edges"] for x in cols),
        rows=rows,
    )


def main(name):
    cfg = json.loads(Path("ops", name + ".json").read_text())
    folder = Path("runs", name)
    folder.mkdir()
    save(folder / "config.json", cfg)
    ctx = mp.get_context("spawn")
    barriers = {w: ctx.Barrier(w, timeout=600) for w in set(cfg["worlds"])}
    devices = max(cfg["worlds"])
    common = ctx.Barrier(devices, timeout=1200)
    workers = [
        ctx.Process(target=run_rank, args=(r, folder, cfg, common, barriers))
        for r in range(devices)
    ]
    stop = threading.Event()
    thread = threading.Thread(target=watch, args=(folder, stop), daemon=True)
    thread.start()
    try:
        for w in workers:
            w.start()
        for w in workers:
            w.join()
    finally:
        stop.set()
        thread.join(16)
    if any(p.exitcode != 0 for p in workers):
        raise RuntimeError([p.exitcode for p in workers])
    save(folder / "summary.json", summarize(folder))
    (folder / "PASS").write_text("All input and output shards identical across all world sizes.\n")
    print("OK", name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    main(p.parse_args().name)
