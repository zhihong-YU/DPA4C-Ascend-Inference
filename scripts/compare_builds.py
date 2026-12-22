"""Compare two CUDA builds, allowing only nvcc temporary IDs in the static string table."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sections(path):
    result = {}
    for line in subprocess.check_output(
        ["readelf", "-SW", str(path)],
        text=True,
        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
    ).splitlines():
        m = re.match(
            r"\s*\[\s*\d+\]\s+(\.\S+)\s+\S+\s+[\da-fA-F]+\s+([\da-fA-F]+)\s+([\da-fA-F]+)",
            line,
        )
        if m:
            name, start, length = m.groups()
            result[name] = (int(start, 16), int(length, 16))
    return result


def compare(first, second):
    header = sections(first)
    if header != sections(second) or not {".strtab", ".text", ".nv_fatbin"} <= header.keys():
        raise ValueError("Expected matching ELF layouts and CUDA sections")

    def inspect(path):
        raw = path.read_bytes()

        def extract(name):
            offset, size = header[name]
            return raw[offset : offset + size]

        symbols = extract(".strtab")
        new, count = re.subn(rb"tmpxft_[0-9a-fA-F]{8}(?=_)", b"tmpxft_00000000", symbols)
        start, length = header[".strtab"]
        normalized = raw[:start] + new + raw[start + length :]
        return dict(
            sha256=sha(raw),
            bytes=len(raw),
            text_sha256=sha(extract(".text")),
            nv_fatbin_sha256=sha(extract(".nv_fatbin")),
            nv_fatbin_bytes=len(extract(".nv_fatbin")),
            temporary_names=count,
            normalized_sha256=sha(normalized),
        )

    a, b = inspect(first), inspect(second)
    if not all(a[k] == b[k] for k in a if k != "sha256"):
        raise ValueError("Builds differ beyond nvcc temporary names")
    return dict(binary_identical=a["sha256"] == b["sha256"], tested=a, rebuilt=b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tested", type=Path)
    p.add_argument("rebuilt", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            compare(a.tested.resolve(strict=True), a.rebuilt.resolve(strict=True)),
            indent=2,
        )
    )
