"""Use PyTorch's exact FP16 SiLU table for SM70 split SwiGLU."""

import ctypes as ct
from pathlib import Path

import torch
import torch.nn.functional as F

LIBRARY = Path(__file__).with_name("libv100_moe_activation_lut.so")


class NativeMoELUTActivation:
    def __init__(self, path=None):
        self.lib = ct.CDLL(str(Path(path or LIBRARY).resolve()))
        self.call = self.lib.lingbot_v100_moe_activation_lut
        self.call.argtypes = [ct.c_void_p] * 3 + [ct.c_int64, ct.c_void_p]
        self.call.restype = ct.c_int
        # Each entry is the exact FP16 output of the installed Torch SiLU.
        # Index directly by the unsigned representation of the input half.
        patterns = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.float16)
        self.table = F.silu(patterns).contiguous()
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
            or projected.device != self.table.device
            or projected.device.index != torch.cuda.current_device()
            or projected.data_ptr() % 4
            or gate.data_ptr() % 4
        ):
            raise ValueError("Native LUT activation requires aligned contiguous matching CUDA FP16 projections")
        status = self.call(
            projected.data_ptr(),
            gate.data_ptr(),
            self.table.data_ptr(),
            projected.numel(),
            torch.cuda.current_stream(projected.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"Native LUT activation CUDA launch error {status}")
        self.calls += 1
        return projected
