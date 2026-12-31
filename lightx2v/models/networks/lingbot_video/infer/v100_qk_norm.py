"""Exact SM70 Q/K RMS epilogue and input conversion for Torch complex RoPE."""

import ctypes as ct
from pathlib import Path

import torch

from lightx2v.models.networks.lingbot_video.infer.v100_rms_modulation import SQUARE_LIBRARY

LIBRARY = Path(__file__).with_name("libv100_qk_norm.so")
ROPE_LIBRARY = Path(__file__).with_name("libv100_qk_rope.so")
FULL_LIBRARY = Path(__file__).with_name("libv100_qk_full.so")


class NativeQKNorm:
    def __init__(self, rope_mode=None, fused_variance=False, full_rope=False):
        self.lib = ct.CDLL(str(LIBRARY.resolve()))
        self.call = self.lib.lingbot_v100_qk_norm
        self.call.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_void_p]
        self.call.restype = ct.c_int
        self.square_lib = ct.CDLL(str(SQUARE_LIBRARY.resolve()))
        self.square_call = self.square_lib.lingbot_v100_rms_square
        self.square_call.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
        self.square_call.restype = ct.c_int
        self.calls = 0
        self.variance = None
        if fused_variance:
            from lightx2v.models.networks.lingbot_video.infer.v100_rms_variance import NativeRMSVariance

            self.variance = NativeRMSVariance()
        self.rope_calls = 0
        self.rope_mode = rope_mode
        self.rope_call = None
        if rope_mode is not None:
            if type(rope_mode) is not int or not 0 <= rope_mode <= 8:
                raise ValueError("Expected validated RoPE contraction mode 0 through 8")
            self.rope_lib = ct.CDLL(str(ROPE_LIBRARY.resolve()))
            self.rope_call = self.rope_lib.lingbot_v100_qk_rope
            self.rope_call.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_int, ct.c_void_p]
            self.rope_call.restype = ct.c_int

        self.full_calls = 0
        self.full_call = None
        if full_rope:
            if rope_mode != 4 or not fused_variance:
                raise ValueError("Full Q/K RoPE requires the validated Phase 36 mode 4")
            self.full_lib = ct.CDLL(str(FULL_LIBRARY.resolve()))
            self.full_call = self.full_lib.lingbot_v100_qk_full
            self.full_call.argtypes = [ct.c_void_p] * 7 + [ct.c_int, ct.c_float, ct.c_float, ct.c_void_p]
            self.full_call.restype = ct.c_int

    def _validate(self, norm, x):
        if x.ndim != 3 or x.shape[1:] != (16, 128) or x.shape[0] <= 0:
            raise ValueError("Native Q/K normalization requires [tokens, 16, 128]")
        weight = norm._get_actual_weight()
        if weight is None or weight.shape != (128,):
            raise ValueError("Expected a 128-element Q/K RMS weight")
        for tensor, dtype, alignment in ((x, torch.float16, 4), (weight, torch.float32, 8)):
            if tensor.dtype != dtype or not tensor.is_cuda or tensor.device != x.device or not tensor.is_contiguous() or tensor.data_ptr() % alignment:
                raise ValueError("Unexpected native Q/K tensor dtype, layout or alignment")
        if torch.cuda.current_device() != x.device.index:
            raise ValueError("Native Q/K tensors must be on current CUDA device")
        return weight

    def _inverse(self, norm, x):
        weight = self._validate(norm, x)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        if self.variance is not None:
            variance = self.variance.mean_square(x)
        else:
            # Same contiguous 2048 values per token as Phase 32,
            # but the mean must reduce the original 128-wide heads.
            squared = torch.empty_like(x, dtype=torch.float32)
            status = self.square_call(x.data_ptr(), squared.data_ptr(), x.shape[0], stream)
            if status:
                raise RuntimeError(f"Native Q/K square CUDA launch error {status}")
            variance = squared.mean(-1, keepdim=True)
            del squared
        inverse = torch.rsqrt(variance + norm.eps)
        return weight, inverse, stream

    def normalized_float(self, norm, x):
        weight, inverse, stream = self._inverse(norm, x)
        output = torch.empty_like(x, dtype=torch.float32)
        status = self.call(x.data_ptr(), inverse.data_ptr(), weight.data_ptr(), output.data_ptr(), x.shape[0], stream)
        if status:
            raise RuntimeError(f"Native Q/K normalization CUDA launch error {status}")
        self.calls += 1
        return output

    def apply_single(self, norm, x, freqs):
        if freqs.shape != (x.shape[0], 64) or freqs.dtype != torch.complex64 or freqs.device != x.device or not freqs.is_contiguous():
            raise ValueError("Expected contiguous complex64 interleaved RoPE frequencies")
        if self.rope_call is not None:
            if freqs.data_ptr() % 8:
                raise ValueError("Unaligned complex RoPE frequencies")
            weight, inverse, stream = self._inverse(norm, x)
            output = torch.empty_like(x)
            status = self.rope_call(x.data_ptr(), inverse.data_ptr(), weight.data_ptr(), freqs.data_ptr(), output.data_ptr(), x.shape[0], self.rope_mode, stream)
            if status:
                raise RuntimeError(f"Native Q/K RoPE CUDA launch error {status}")
            self.calls += 1
            self.rope_calls += 1
            return output
        x_float = self.normalized_float(norm, x)
        # Preserve Torch's exact complex multiplication and final half cast.
        pairs = torch.view_as_complex(x_float.reshape(*x.shape[:-1], 64, 2))
        return torch.view_as_real(pairs * freqs.unsqueeze(1)).flatten(-2).to(x.dtype)

    def apply(self, attn, q, k, freqs):
        if self.full_call is None:
            return self.apply_single(attn.norm_q, q, freqs), self.apply_single(attn.norm_k, k, freqs)
        qw, kw = self._validate(attn.norm_q, q), self._validate(attn.norm_k, k)
        if k.shape != q.shape or k.device != q.device:
            raise ValueError("Expected matching Q/K geometry")
        if freqs.shape != (q.shape[0], 64) or freqs.dtype != torch.complex64 or freqs.device != q.device or not freqs.is_contiguous() or freqs.data_ptr() % 8:
            raise ValueError("Expected aligned complex64 interleaved RoPE frequencies")
        qo, ko = torch.empty_like(q), torch.empty_like(k)
        status = self.full_call(
            q.data_ptr(),
            k.data_ptr(),
            qw.data_ptr(),
            kw.data_ptr(),
            freqs.data_ptr(),
            qo.data_ptr(),
            ko.data_ptr(),
            q.shape[0],
            attn.norm_q.eps,
            attn.norm_k.eps,
            torch.cuda.current_stream(q.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"Native full Q/K RoPE CUDA launch error {status}")
        self.calls += 2
        self.rope_calls += 2
        self.full_calls += 1
        return qo, ko
