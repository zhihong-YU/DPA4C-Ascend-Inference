"""Register FlagGems implementations only while building the single-device graphs."""

import contextlib
import math

import torch
import triton

from .kernels import layout
from .kernels.common import cores, opt
from .kernels.matmul import cube, two


def _pointwise(key, dst, other, *, alpha=1):
    if alpha != 1 or not torch.is_tensor(other) or other.device != dst.device:
        return None
    if not layout.safe(dst) or not layout.safe(other):
        return None
    copy = key == "copy_"
    inplace = copy or key == "add_.Tensor"
    x, y = (other, dst) if copy else (dst, other)
    if inplace and (torch._C._overlaps(dst, other) or not layout.dense(dst)):
        return None
    if key == "mul.Tensor":
        return layout.column(x, y, True)
    if x.shape != y.shape:
        return None
    value = layout.move(x, y, not copy, inplace=key == "add_.Tensor")
    if value is not None:
        return value
    if inplace:
        out = dst
    elif x.stride() == y.stride() and layout.dense(x):
        # Preserve plane order on a dense residual add. Some torch_npu builds
        # allocate empty_like as row-major even when inputs share a permutation.
        out = x.new_empty(x.numel()).as_strided(x.shape, x.stride())
    else:
        out = x.new_empty(x.shape)
    if x.stride() == y.stride() == out.stride() and layout.dense(x):
        j, k = 1, 1
        a = b = c = (0, 0, 0, 0)
    else:
        spec = layout.plan(tuple(x.shape), x.stride(), tuple(y.shape), y.stride(), copy)
        if spec is None:
            return None
        j, k, a, b = spec
        c = b if copy else a if inplace else (0, 0, 0, 0)
        if not inplace and not out.is_contiguous():
            out = x.new_empty(x.shape)
    n = math.prod(x.shape)
    layout.dpfx_map[(min(cores, triton.cdiv(n, 2048)),)](
        x, y, out, n, 0.0, 0 if copy else 1, False, j, k, *a, *b, *c, 2048, **opt
    )
    return out


def _route(key, x, *args, **kw):
    if key == "cat.out":
        return layout.columns(x, *args, **kw)
    if x.device.type != "npu":
        return None
    if key == "mm.out":
        y = args[0]
        if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[0]:
            return None
        if y.shape == (384, 384) and not y.is_contiguous():
            return cube(x, y, kw["out"], (128, 128, 128))
    elif key == "bmm.out":
        return two(x, args[0], kw["out"])
    elif key == "index_select":
        return layout.select(x, *args)
    elif key == "sum.IntList_out":
        out = kw["out"]
        if (
            args
            and args[0] in ([0], (0,))
            and x.dtype == kw.get("dtype") == out.dtype == torch.int32
            and x.ndim == 1
            and x.is_contiguous()
            and x.numel() % 2048 == 0
            and 2048 <= x.numel() <= 65536
            and out.ndim == 0
        ):
            layout.dpfx_edge_count[(1,)](x, out, x.numel(), 2048, **opt)
            return out
    elif key == "copy_":
        return _pointwise(key, x, args[0])
    else:
        return _pointwise(key, x, *args, **kw)
    return None


@contextlib.contextmanager
def capture_ops():
    """Use a dedicated inference process. Unmatched operations redispatch to torch_npu."""
    keys = (
        "mm.out",
        "bmm.out",
        "cat.out",
        "index_select",
        "copy_",
        "sum.IntList_out",
        "add.Tensor",
        "add_.Tensor",
        "mul.Tensor",
    )
    backend = "PrivateUse1"
    ks = torch._C.DispatchKeySet(torch._C.DispatchKey.PrivateUse1)

    def wrap(key):
        fallback = torch.library.get_kernel("aten::" + key, backend)

        def call(*args, **kwargs):
            result = _route(key, *args, **kwargs)
            if result is not None:
                return result
            return fallback.call_boxed(ks, *args, **kwargs)

        return call

    lib = torch.library.Library("aten", "IMPL", backend)
    try:
        for key in keys:
            lib.impl(key, wrap(key))
        yield
    finally:
        lib._destroy()
