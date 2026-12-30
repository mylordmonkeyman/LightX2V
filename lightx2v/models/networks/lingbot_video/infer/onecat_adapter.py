"""Eager SM70 dense attention using the vendored, locally built 1CatRT kernel."""

import ctypes
import math
from pathlib import Path

import torch

# Keep the optional shared library with the vendored source/license bundle,
# not in the LightX2V Python package or a user's private cache.
_LIB = Path(__file__).resolve().parents[5] / "third_party" / "onecatrt" / "build" / "libonecat_dense.so"
_lib = ctypes.CDLL(str(_LIB))
_fn = _lib.lingbot_onecat_forward
_fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
_fn.restype = ctypes.c_int


def attention(q, k, v, softmax_scale=None, causal=False):
    """Full noncausal BSHD attention; the kernel reads contiguous BHSD Q/K/V."""
    if q.ndim != 4 or any(t.shape != q.shape or t.dtype != torch.float16 or t.device != q.device for t in (q, k, v)):
        raise ValueError("1CatRT requires equal-shaped FP16 Q/K/V in BSHD layout")
    b, s, h, d = q.shape
    if causal or d != 128 or not q.is_cuda or torch.cuda.get_device_capability(q.device) != (7, 0):
        raise ValueError("1CatRT LingBot adapter requires noncausal D128 attention on SM70 CUDA")
    if softmax_scale is not None and not math.isclose(softmax_scale, 1 / math.sqrt(d)):
        raise ValueError("1CatRT uses the standard attention scale")

    with torch.cuda.device(q.device):
        qh, kh, vh = (t.transpose(1, 2).contiguous() for t in (q, k, v))
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        rc = _fn(
            qh.data_ptr(),
            kh.data_ptr(),
            vh.data_ptr(),
            out.data_ptr(),
            b,
            s,
            h,
            d,
            q.device.index,
            torch.cuda.current_stream(q.device).cuda_stream,
        )
    if rc:
        raise RuntimeError(f"1CatRT CUDA error: {rc}")
    return out
