"""Synchronized data-parallel inference on one node. Common clock and disjoint input shards."""

import multiprocessing as mp
from pathlib import Path
import argparse
import json
import os
import time
import traceback
import threading
import re
import subprocess


def watch(path, stop):
    # NPU-SMI reports physical HBM including runtime reservations.
    pattern = re.compile(
        r"\|\s*[01]\s+(\d+)\s*\|\s*[0-9A-Fa-f:]{10}\.[0-9]\s*\|\s*(\d+)\s+.*?\s+(\d+)\s*/\s*65536\b"
    )
    with (path / "hbm.jsonl").open("x") as out:
        while not stop.is_set():
            ts = time.time_ns()
            try:
                snap = subprocess.run(
                    ["npu-smi", "info"], timeout=12, capture_output=True, text=True, check=True
                ).stdout
                rows = {a: [int(b), int(c)] for a, b, c in pattern.findall(snap)}
                processes = re.findall(
                    r"\|\s*(\d+)\s+([01])\s*\|\s*\d+\s*\|\s*([\w.-]+)\s*\|\s*(\d+)\s*\|", snap
                )
                p = [[int(a) * 2 + int(b), c, int(d)] for a, b, c, d in processes]
                if not rows and not (path / "smi-format.txt").exists():
                    (path / "smi-format.txt").write_text("\n".join(snap.splitlines()[:13]))
                rec = dict(time_ns=ts, end_ns=time.time_ns(), devices=rows, processes=p)
            except Exception as err:
                rec = dict(time_ns=ts, error=str(err))
            print(json.dumps(rec), file=out, flush=True)
            stop.wait(1.6)


def save(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))
    tmp.replace(path)


def rank_worker(i, folder, config, common, groups):
    rank = config["cards"][i]
    try:
        allowed = sorted(os.sched_getaffinity(0))
        count = len(allowed) // 16
        cpus = allowed[rank * count : rank * count + max(1, count - 8)] or allowed
        os.sched_setaffinity(0, cpus)
        from lab.measure import Trial

        trial = Trial(rank, i, **config["case"])
        out = dict(info=trial.info, phases=[])
        path = folder / f"rank{i}.json"
        save(path, out)
        common.wait()
        for j, spec in enumerate(config["phases"]):
            world = spec["world"]
            if i == 0:
                print(
                    "PHASE",
                    j,
                    "x",
                    world,
                    "host",
                    spec.get("host", False),
                    spec.get("mode", "sync"),
                    flush=True,
                )
            common.wait()
            if i < world:
                args = {k: v for k, v in spec.items() if k != "world"}
                start = time.time_ns()
                rec = trial.run(barrier=groups[world], **args)
                rec.update(phase=j, world=world, begin_ns=start, end_ns=time.time_ns())
                out["phases"].append(rec)
                save(path, out)
                if i == 0:
                    print("SCORE", j, world, round(rec["ms"], 4), round(rec["mfu"], 3), flush=True)
            common.wait()
        if config.get("check"):
            from lab.verify import validate

            out["accuracy"] = validate(trial, config["check"])
        # Validate fresh inputs on every device, then restore and recheck the original output.
        from dpa4c_ascend.benchmark import output_digest, _outputs

        orig = trial.args[0][:1].clone()
        trial.args[0][0, 0, 0] += 0.05
        v, e = trial.call()
        if output_digest(_outputs(v)) == trial.signature:
            raise RuntimeError("Input did not update")
        trial.args[0][:1].copy_(orig)
        trial.check(*trial.call())
        out["dynamic_input"] = True
        out["finished_ns"] = time.time_ns()
        save(path, out)
        common.wait()
        if i == 0:
            print("DONE", folder.name, flush=True)
    except BaseException:
        (folder / f"rank{i}.err").write_text(traceback.format_exc())
        for barrier in [common, *groups.values()]:
            try:
                barrier.abort()
            except Exception:
                pass
        raise


def run(name):
    cfg = json.loads(Path("ops", name + ".json").read_text())
    folder = Path("runs", name)
    folder.mkdir(parents=True)
    size = len(cfg["cards"])
    assert len(set(cfg["cards"])) == size and size > 0
    worlds = {s["world"] for s in cfg["phases"]}
    assert 0 < min(worlds) and max(worlds) <= size
    save(folder / "config.json", cfg)
    ctx = mp.get_context("spawn")
    common = ctx.Barrier(size, timeout=1200)
    groups = {w: ctx.Barrier(w, timeout=600) for w in worlds}
    workers = [
        ctx.Process(target=rank_worker, args=(r, folder, cfg, common, groups)) for r in range(size)
    ]
    stop = threading.Event()
    thread = threading.Thread(target=watch, args=(folder, stop), daemon=True)
    thread.start()
    try:
        for p in workers:
            p.start()
        for p in workers:
            p.join()
    finally:
        stop.set()
        thread.join(16)
    if any(p.exitcode != 0 for p in workers):
        raise RuntimeError([p.exitcode for p in workers])
    print("OK", name)
    (folder / "PASS").write_text("All shapes, output checks and barriers passed.\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    run(p.parse_args().name)
