"""SM70 FP32 RMS normalization epilogue fused with modulation."""

import ctypes as ct
from pathlib import Path

import torch

LIBRARY = Path(__file__).with_name("libv100_rms_modulation.so")
SQUARE_LIBRARY = Path(__file__).with_name("libv100_rms_square.so")
FULL_LIBRARY = Path(__file__).with_name("libv100_rms_full.so")


class NativeRMSModulation:
    def __init__(self, fused_square=False, fused_variance=False, full_modulation=False):
        self.lib = ct.CDLL(str(LIBRARY.resolve()))
        self.call = self.lib.lingbot_v100_rms_modulation
        self.call.argtypes = [ct.c_void_p] * 6 + [ct.c_int, ct.c_int, ct.c_void_p]
        self.call.restype = ct.c_int
        self.calls = 0
        self.square_call = None
        self.square_calls = 0
        self.variance = None
        if fused_variance:
            if not fused_square:
                raise ValueError("Native variance requires Phase 32 fused square")
            from lightx2v.models.networks.lingbot_video.infer.v100_rms_variance import NativeRMSVariance

            self.variance = NativeRMSVariance()
        if fused_square:
            self.square_lib = ct.CDLL(str(SQUARE_LIBRARY.resolve()))
            self.square_call = self.square_lib.lingbot_v100_rms_square
            self.square_call.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
            self.square_call.restype = ct.c_int

        self.full_calls = 0
        self.full_call = None
        if full_modulation:
            if not fused_variance:
                raise ValueError("Full RMS modulation requires native variance")
            self.full_lib = ct.CDLL(str(FULL_LIBRARY.resolve()))
            self.full_call = self.full_lib.lingbot_v100_rms_full
            self.full_call.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_int, ct.c_float, ct.c_void_p]
            self.full_call.restype = ct.c_int

    def squared_fp32(self, input_tensor):
        if self.square_call is None:
            return input_tensor.to(torch.float32).pow(2)
        if (
            input_tensor.ndim != 2
            or input_tensor.shape[1] != 2048
            or input_tensor.shape[0] <= 0
            or input_tensor.dtype != torch.float16
            or not input_tensor.is_cuda
            or not input_tensor.is_contiguous()
            or input_tensor.data_ptr() % 4
            or torch.cuda.current_device() != input_tensor.device.index
        ):
            raise ValueError("Unexpected native square input")
        output = torch.empty_like(input_tensor, dtype=torch.float32)
        status = self.square_call(
            input_tensor.data_ptr(),
            output.data_ptr(),
            input_tensor.shape[0],
            torch.cuda.current_stream(input_tensor.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"Native RMS square CUDA launch error {status}")
        self.square_calls += 1
        return output

    def _apply(self, norm_weight, input_tensor, scale, other, residual):
        if input_tensor.ndim != 2 or input_tensor.shape[1] != 2048 or input_tensor.shape[0] <= 0:
            raise ValueError("Expected [tokens, 2048] RMS input")
        weight = norm_weight._get_actual_weight()
        other_shape = input_tensor.shape if residual else (1, 2048)
        if weight is None or weight.shape != (2048,) or scale.shape != (1, 2048) or other.shape != other_shape:
            raise ValueError("Unexpected RMS modulation operands")
        for tensor, dtype, alignment in (
            (input_tensor, torch.float16, 4),
            (weight, torch.float32, 8),
            (scale, torch.float32, 8),
            (other, torch.float16 if residual else torch.float32, 4 if residual else 8),
        ):
            if tensor.dtype != dtype or tensor.device != input_tensor.device or not tensor.is_cuda or not tensor.is_contiguous() or tensor.data_ptr() % alignment:
                raise ValueError("Unexpected RMS modulation tensor dtype, layout or alignment")
        if torch.cuda.current_device() != input_tensor.device.index:
            raise ValueError("RMS modulation tensors must be on current CUDA device")
        if self.full_call is not None and input_tensor.shape[0] >= 16:
            output = torch.empty_like(input_tensor)
            status = self.full_call(
                input_tensor.data_ptr(),
                weight.data_ptr(),
                scale.data_ptr(),
                other.data_ptr(),
                output.data_ptr(),
                input_tensor.shape[0],
                int(residual),
                norm_weight.eps,
                torch.cuda.current_stream(input_tensor.device).cuda_stream,
            )
            if status:
                raise RuntimeError(f"Native full RMS modulation CUDA launch error {status}")
            self.calls += 1
            self.full_calls += 1
            return output
        # Preserve the original epsilon and rsqrt; use the exact-order
        # native variance only for the validated contiguous row geometry.
        if self.variance is not None and input_tensor.shape[0] >= 16:
            variance = self.variance.mean_square(input_tensor)
        else:
            variance = self.squared_fp32(input_tensor).mean(-1, keepdim=True)
        inv_rms = torch.rsqrt(variance + norm_weight.eps)
        output = torch.empty_like(input_tensor)
        status = self.call(
            input_tensor.data_ptr(),
            inv_rms.data_ptr(),
            weight.data_ptr(),
            scale.data_ptr(),
            other.data_ptr(),
            output.data_ptr(),
            input_tensor.shape[0],
            int(residual),
            torch.cuda.current_stream(input_tensor.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"Native RMS modulation CUDA launch error {status}")
        self.calls += 1
        return output

    def affine(self, norm_weight, input_tensor, scale, shift):
        return self._apply(norm_weight, input_tensor, scale, shift, False)

    def residual(self, norm_weight, input_tensor, gate, hidden):
        return self._apply(norm_weight, input_tensor, gate, hidden, True)
