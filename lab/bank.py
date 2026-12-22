"""Share a single value and tangent between opposite orientations of a compacted pair."""

import torch
from dpa4c_ascend.bridge import native
from dpa4c_ascend.kernels.common import opt
from dpa4c_ascend.kernels.radial import dpfx_raw_basis, dpfx_gate_tangent
from dpa4c_ascend.kernels.compact import project
from .cross import operation

CHUNK = 4096
SLAB = 2048


def init_ops():
    for name in ("bank_scan", "bank_pair"):
        operation(name)


def enqueue(name, values, m, bins, mode, blocks):
    if len(values) > 9 or not all(
        v.is_contiguous()
        and v.device.type == "npu"
        and v.device == values[0].device
        and v.dtype in (torch.float32, torch.int32)
        for v in values
    ):
        raise ValueError("Invalid bank operands")
    pointers = [v.data_ptr() for v in values]
    pointers.extend([pointers[-1]] * (9 - len(pointers)))
    rc = native().queue(
        ("dpa_" + name).encode(),
        operation(name),
        torch.npu.current_stream().npu_stream,
        *pointers,
        m,
        bins,
        mode,
        blocks,
    )
    if rc:
        raise RuntimeError(f"Unable to enqueue {name} ({rc})")


def compact_pairs(radius, inverse, m, slots):
    length, span = m * slots, SLAB * slots
    if not (
        m % SLAB == 0
        and 0 < span < 2**20
        and span % CHUNK == 0
        and length == radius.numel() == inverse.numel()
        and radius.dtype == torch.float32
        and inverse.dtype == torch.int32
        and inverse.ndim == 1
    ):
        raise ValueError("Unsupported compacted radial input")
    compact = torch.empty_like(radius)
    limits = inverse.new_empty(length // CHUNK, 8)
    owner = torch.empty_like(inverse)
    enqueue(
        "bank_scan", (radius, compact, owner, limits), length, span, 0, min(32, length // CHUNK)
    )
    peer = torch.index_select(owner, 0, inverse)
    # At most one endpoint of each pair has a nonzero slot. Slot zero is also valid.
    shared = torch.maximum(owner, peer)
    return shared, compact.view(-1), limits[:, 0]


def project_bank(pipeline, radii, limits, pieces, m, slots):
    freq, a, b = pipeline.p.mlp
    hf = pipeline.p.hf32
    span = SLAB * slots
    assert (
        len(pieces) * 32 == slots
        and limits.numel() * CHUNK == m * slots
        and radii.numel() == m * slots
    )
    basis = radii.new_empty(2 * CHUNK, 16)
    pre = radii.new_empty(2 * CHUNK, 768)
    act = radii.new_zeros(2 * CHUNK, 384)
    bank = radii.new_empty(2 * span, 160)
    nt = pipeline.p.ntypes
    if not 0 < nt <= 16:
        raise ValueError("Unsupported type count")
    for start in range(0, m, SLAB):
        for row in range(0, span, CHUNK):
            j = start * slots + row
            limit = limits[j // CHUNK :]
            dpfx_raw_basis[(24,)](radii[j : j + CHUNK], freq, basis, CHUNK, 128, hf, limit, **opt)
            project(basis, a, pre, limit)
            dpfx_gate_tangent[(32,)](pre, act, CHUNK, 384, 8, hf, limit, **opt)
            project(act, b, bank[2 * row : 2 * (row + CHUNK)], limit)
        nodes = slice(start, start + SLAB)
        edges = slice(start * 32, (start + SLAB) * 32)
        for s, _, tape, key in pieces:
            _, _, d, z, w, slope, _, counts, _ = tape
            enqueue(
                "bank_pair",
                (
                    pipeline.p.coeff,
                    key[edges],
                    bank,
                    w[edges],
                    slope[edges],
                    s[nodes],
                    z[edges],
                    d[edges],
                    counts[nodes],
                ),
                SLAB,
                nt * nt,
                nt + (slots << 8),
                32,
            )
    for _, mat, tape, _ in pieces:
        torch.bmm(tape[-1].transpose(1, 2), tape[3].view(m, 32, 16), out=mat)


if __name__ == "__main__":
    init_ops()
    print("PASS bank kernels")
