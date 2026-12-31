"""Exact SM70 expert dispatch, preserving PyTorch's unstable sort order."""

import ctypes as ct
from pathlib import Path

import torch

LIBRARY = Path(__file__).with_name("libv100_moe_dispatch.so")


class NativeMoEDispatch:
    def __init__(self, path=None):
        self.lib = ct.CDLL(str(Path(path or LIBRARY).resolve()))
        self.call = self.lib.lingbot_v100_moe_dispatch
        self.call.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_void_p]
        self.call.restype = ct.c_int
        self.calls = 0

    def __call__(self, tokens, expert_ids):
        if (
            tokens.ndim != 2
            or tokens.shape[1] != 2048
            or expert_ids.shape != (tokens.shape[0], 8)
            or tokens.dtype != torch.float16
            or expert_ids.dtype != torch.int32
            or not tokens.is_cuda
            or tokens.device != expert_ids.device
            or not tokens.is_contiguous()
            or not expert_ids.is_contiguous()
            or tokens.data_ptr() % 16
            or tokens.device.index != torch.cuda.current_device()
        ):
            raise ValueError("Native dispatch requires contiguous aligned SM70 FP16 tokens, hidden=2048, and int32 top-8 indices")
        keys, order = torch.sort(expert_ids.reshape(-1).to(torch.int64), stable=False)
        output = torch.empty((order.numel(), 2048), device=tokens.device, dtype=tokens.dtype)
        counts = torch.empty(128, device=tokens.device, dtype=torch.int64)
        status = self.call(
            tokens.data_ptr(),
            keys.data_ptr(),
            order.data_ptr(),
            output.data_ptr(),
            counts.data_ptr(),
            order.numel(),
            torch.cuda.current_stream(tokens.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"Native dispatch CUDA launch error {status}")
        self.calls += 1
        return output, order, None, counts
