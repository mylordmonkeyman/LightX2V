"""Opt-in SM70 split SwiGLU activation, retaining both FP16 roundings."""

import ctypes as ct
from pathlib import Path

import torch

LIBRARY = Path(__file__).with_name("libv100_moe_activation.so")


class NativeMoEActivation:
    def __init__(self, path=None):
        self.lib = ct.CDLL(str(Path(path or LIBRARY).resolve()))
        self.call = self.lib.lingbot_v100_moe_activation
        self.call.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_void_p]
        self.call.restype = ct.c_int
        self.calls = 0

    def __call__(self, projected, gate):
        if (
            gate is None
            or projected.dtype != torch.float16
            or gate.dtype != torch.float16
            or projected.shape != gate.shape
            or not projected.is_contiguous()
            or not gate.is_contiguous()
            or not projected.is_cuda
            or projected.device != gate.device
            or projected.device.index != torch.cuda.current_device()
        ):
            raise ValueError("Native expert activation requires matching contiguous CUDA FP16 split projections")
        status = self.call(projected.data_ptr(), gate.data_ptr(), projected.numel(), torch.cuda.current_stream(projected.device).cuda_stream)
        if status:
            raise RuntimeError(f"Native expert activation CUDA launch error {status}")
        self.calls += 1
        return projected
