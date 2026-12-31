"""SM70 contiguous half square/mean with the PyTorch 2.10 reduction order."""

import ctypes as ct
from pathlib import Path

import torch

LIBRARY = Path(__file__).with_name("libv100_rms_variance.so")


class NativeRMSVariance:
    def __init__(self):
        self.lib = ct.CDLL(str(LIBRARY.resolve()))
        self.call = self.lib.lingbot_v100_rms_variance
        self.call.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
        self.call.restype = ct.c_int
        self.calls = 0

    def mean_square(self, x):
        width = x.shape[-1]
        rows = x.numel() // width
        if (
            width not in (128, 2048)
            or rows < 16
            or x.numel() > (2**31 - 1) // 4
            or x.dtype != torch.float16
            or not x.is_cuda
            or not x.is_contiguous()
            or x.data_ptr() % 4
            or torch.cuda.current_device() != x.device.index
        ):
            raise ValueError("Unsupported native RMS variance input")
        output = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)
        status = self.call(x.data_ptr(), output.data_ptr(), rows, width, torch.cuda.current_stream(x.device).cuda_stream)
        if status:
            raise RuntimeError(f"Native RMS variance CUDA launch error {status}")
        self.calls += 1
        return output
