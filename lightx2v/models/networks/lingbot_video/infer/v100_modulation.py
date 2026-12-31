"""Opt-in SM70 modulation and residual epilogues, without FMA contraction."""

import ctypes as ct
from pathlib import Path

import torch

LIBRARY = Path(__file__).with_name("libv100_modulation.so")


class NativeModulation:
    def __init__(self):
        self.lib = ct.CDLL(str(LIBRARY.resolve()))
        self.call = self.lib.lingbot_v100_modulation
        self.call.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_int, ct.c_void_p]
        self.call.restype = ct.c_int
        self.calls = 0

    def _apply(self, norm, scale, other, residual):
        if norm.ndim != 2 or norm.shape[1] != 2048 or norm.shape[0] == 0:
            raise ValueError("Expected [tokens, 2048] modulation input")
        other_shape = norm.shape if residual else (1, 2048)
        if scale.shape != (1, 2048) or other.shape != other_shape:
            raise ValueError("Unexpected broadcast modulation operands")
        for tensor, dtype, alignment in (
            (norm, torch.float16, 4),
            (scale, torch.float32, 8),
            (other, torch.float16 if residual else torch.float32, 4 if residual else 8),
        ):
            if tensor.dtype != dtype or tensor.device != norm.device or not tensor.is_cuda or not tensor.is_contiguous() or tensor.data_ptr() % alignment:
                raise ValueError("Unexpected native modulation tensor dtype, layout or alignment")
        if torch.cuda.current_device() != norm.device.index:
            raise ValueError("Native modulation tensors must be on the current CUDA device")
        output = torch.empty_like(norm)
        status = self.call(
            norm.data_ptr(),
            scale.data_ptr(),
            other.data_ptr(),
            output.data_ptr(),
            norm.shape[0],
            int(residual),
            torch.cuda.current_stream(norm.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"Native modulation CUDA launch error {status}")
        self.calls += 1
        return output

    def affine(self, norm, scale, shift):
        return self._apply(norm, scale, shift, False)

    def residual(self, norm, gate, hidden):
        return self._apply(norm, gate, hidden, True)
