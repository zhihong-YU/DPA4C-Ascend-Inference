"""Verify official code provenance, differential MFU accounting and CUDA build details."""

from __future__ import annotations

import hashlib


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(proof, primary, root):
    engine = primary["engine"]
    diff = proof["rebuild"]
    old, new = diff["tested"], diff["rebuilt"]
    fit = proof.get("tf32_fit")
    if fit is not None:
        updated = fit["patched"]
        base = fit["original"]
        require(
            old["sha256"]
            == base["F.so"]
            == "6040b24715a402b0725ea004df82d8ff46c0057651eff87c6b361602a9a07d72"
            and updated["deepmd_ops.so"]
            == engine["extension_sha256"]
            == "9d97ed5d79b82c7603158ebbcffd80a6ae2d9aa98843252ea62ae29639623ba8"
            and updated["graph_fitting.o"] != base["graph_fitting.o"]
            and len([name for name in base if name.endswith(".o") and name != "graph_fitting.o"])
            == 7
            and updated["graph_fitting.cu"]
            == "17ed7f575ae2283ee96ab28f36a9f829f58e67a83c1d60b4934f27ff9333cc70"
            and updated["fit.patch"]
            == sha(root / "scripts/fit.patch")
            == "c096153904254c2571dce5e0d133dc740c6dbe6aa4572411f251a06751d90294"
            and fit["script_sha256"] == sha(root / "scripts/build_tf32_fit.sh"),
            "Fitting patch or measured extension changed",
        )
    require(
        old["sha256"] == (fit["original"]["F.so"] if fit else engine["extension_sha256"])
        and diff["binary_identical"] == (old["sha256"] == new["sha256"])
        and old["temporary_names"] == 13
        and old["nv_fatbin_bytes"] == 37220176
        and old["nv_fatbin_sha256"]
        == "73587353f2808bc3feb2160577ede4ff5fcf4468c756dc8e61b721332a227851"
        and old["text_sha256"] == "be1614960beb2b826d308b5837956ee049684c1f2625e3c457bb2706da587c28"
        and set(old) == set(new)
        and all(v == new[k] for k, v in old.items() if k != "sha256"),
        "Rebuilt unmodified reference is inconsistent",
    )
    require(
        proof["commit"] == engine["upstream"] and proof["deepmd"] == engine["deepmd"],
        "Provenance or import path changed",
    )
    require(
        proof["installed_files"] == 898
        and proof["matched_installed"] == 896
        and not proof["altered"]
        and not proof["altered_loaded"],
        "Upstream mismatch",
    )
    require(
        set(proof["generated"]) == {"deepmd/_version.py", "deepmd/lib/__init__.py"}
        and len(proof["loaded"]) == proof["matching_loaded"] + len(proof["generated_loaded"]),
        "Imported module count mismatch",
    )
    require(
        proof["upstream_archive_sha256"]
        == "3a3fff9d6f907c964d863be23e521d0d3970c9242cfb21bf11cd202b8c45b287",
        "Unexpected source archive",
    )
    require(
        proof["cuda_build_rules_sha256"]
        == "69e914f3244c85a741452788871fe10ccc82bb6a66fa1fdffdd76edf5a3818f7",
        "Unexpected CUDA build rules",
    )
    manifest = (root / "scripts/cuda-sources.sha256").read_text().splitlines()
    expected = {"source/op/pt/" + v: h for h, v in (line.split() for line in manifest)}
    require(
        len(expected) == 12 and proof["cuda"] == expected,
        "CUDA source inventory mismatch",
    )
    require(
        sha(root / "scripts/build_cuda.sh") == proof["build_script_sha256"],
        "Build recipe changed",
    )


def subcall(item, by_op):
    f, n, e = item["f"], item["n"], item["e"]
    x = (f, f * n, f * n * n, e, 1)
    expected = {op: sum(a * b for a, b in zip(x, row, strict=True)) for op, row in by_op.items()}
    require(
        item["operators"] == {k: q for k, q in expected.items() if q}
        and item["flops"] == sum(expected.values()),
        "Uncompressed ATen operator ledger mismatch",
    )
    if "projection" in item:
        require(
            item["projection"]
            == dict(inputs=[[e + 2, 688], [688, 768]], flop=2 * (e + 2) * 688 * 768),
            "Incorrect ordered-pair projection shape",
        )


def raw_ledger(record, route, coeff, fixture):
    require(
        tuple(record["coeff"]) == coeff and len(record["by_op"]) == 23,
        "Wrong native .pt coefficients",
    )
    require(
        tuple(map(sum, zip(*record["by_op"].values(), strict=True))) == coeff,
        "Inconsistent operator costs",
    )
    require(len(record["probes"]) == 20, "Missing CPU shape probes")
    for item in record["probes"]:
        subcall(item, record["by_op"])
    for trial, frames, total in zip(
        record["reference_gpu"],
        (2048, 6144),
        (2122997049251, 6603363952953),
        strict=True,
    ):
        require(
            trial["frames"] == frames
            and trial["cuda_level"] == 0
            and not trial["compressed"]
            and trial["precision"] == route["h100_requested"]
            and trial["model"] == route["model_sha256"],
            "Reference trace must be the original unfused .pt",
        )
        require(
            trial["steps"] == len(trial["duration_ns"]) and min(trial["duration_ns"]) > 0,
            "Missing reference times",
        )
        if frames == 6144:
            require(trial["input_sha256"] == fixture, "Wrong native ledger input")
        require(
            sum(r["f"] for r in trial["chunks"]) == frames
            and sum(r["flops"] for r in trial["chunks"]) == total,
            "Reference work mismatch",
        )
        for item in trial["chunks"]:
            subcall(item, record["by_op"])
