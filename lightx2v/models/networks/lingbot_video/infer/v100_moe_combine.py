"""Opt-in LingBot SM70 weighted gather, using the tested CUDA pilot."""

import ctypes as ct
from pathlib import Path

import torch

LIBRARY = Path(__file__).with_name("libv100_moe_combine.so")


class NativeCombine:
    def __init__(self, path=None):
        path = Path(path) if path is not None else LIBRARY
        self.lib = ct.CDLL(str(path.resolve()))
        self.call = self.lib.lingbot_v100_combine
        self.call.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_int, ct.c_void_p]
        self.call.restype = ct.c_int

    def __call__(self, permuted, order, scales, mode=0, *, output=None):
        tokens, topk = scales.shape
        if topk != 8 or permuted.shape != (tokens * 8, 2048) or order.shape != (tokens * 8,):
            raise ValueError("Native combine requires hidden=2048, top-k=8")
        for tensor, dtype in ((permuted, torch.float16), (order, torch.int64), (scales, torch.float32)):
            if tensor.dtype != dtype or not tensor.is_contiguous() or tensor.device != permuted.device or not tensor.is_cuda:
                raise ValueError("Unexpected combine tensor layout")
        if torch.cuda.current_device() != permuted.device.index:
            raise ValueError("Native combine requires tensors on the current CUDA device")
        inverse = torch.empty_like(order, dtype=torch.int32)
        if output is None:
            output = torch.empty((tokens, 2048), dtype=permuted.dtype, device=permuted.device)
        elif output.shape != (tokens, 2048) or output.dtype != permuted.dtype or output.device != permuted.device or not output.is_contiguous():
            raise ValueError("Invalid native combine output buffer")
        # All inputs and scratch are on the current CUDA stream, including
        # torch's allocator lifetime for inverse after this function returns.
        status = self.call(
            permuted.data_ptr(),
            order.data_ptr(),
            scales.data_ptr(),
            inverse.data_ptr(),
            output.data_ptr(),
            tokens,
            mode,
            torch.cuda.current_stream(permuted.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"Native combine CUDA launch error {status}")
        return output
