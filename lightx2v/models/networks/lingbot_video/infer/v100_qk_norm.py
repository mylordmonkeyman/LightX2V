"""Exact SM70 Q/K RMS epilogue and input conversion for Torch complex RoPE."""

import ctypes as ct
from pathlib import Path

import torch

from lightx2v.models.networks.lingbot_video.infer.v100_rms_modulation import SQUARE_LIBRARY

LIBRARY = Path(__file__).with_name("libv100_qk_norm.so")


class NativeQKNorm:
    def __init__(self):
        self.lib = ct.CDLL(str(LIBRARY.resolve()))
        self.call = self.lib.lingbot_v100_qk_norm
        self.call.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_void_p]
        self.call.restype = ct.c_int
        self.square_lib = ct.CDLL(str(SQUARE_LIBRARY.resolve()))
        self.square_call = self.square_lib.lingbot_v100_rms_square
        self.square_call.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
        self.square_call.restype = ct.c_int
        self.calls = 0

    def normalized_float(self, norm, x):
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
        stream = torch.cuda.current_stream(x.device).cuda_stream
        # Same contiguous 2048 values per token as the Phase 32 square kernel.
        # The reduction must still be performed over the original 128-wide heads.
        squared = torch.empty_like(x, dtype=torch.float32)
        status = self.square_call(x.data_ptr(), squared.data_ptr(), x.shape[0], stream)
        if status:
            raise RuntimeError(f"Native Q/K square CUDA launch error {status}")
        inverse = torch.rsqrt(squared.mean(-1, keepdim=True) + norm.eps)
        del squared
        output = torch.empty_like(x, dtype=torch.float32)
        status = self.call(x.data_ptr(), inverse.data_ptr(), weight.data_ptr(), output.data_ptr(), x.shape[0], stream)
        if status:
            raise RuntimeError(f"Native Q/K normalization CUDA launch error {status}")
        self.calls += 1
        return output

    def apply_single(self, norm, x, freqs):
        if freqs.shape != (x.shape[0], 64) or freqs.dtype != torch.complex64 or freqs.device != x.device or not freqs.is_contiguous():
            raise ValueError("Expected contiguous complex64 interleaved RoPE frequencies")
        x_float = self.normalized_float(norm, x)
        # Preserve Torch's exact complex multiplication and final half cast.
        pairs = torch.view_as_complex(x_float.reshape(*x.shape[:-1], 64, 2))
        return torch.view_as_real(pairs * freqs.unsqueeze(1)).flatten(-2).to(x.dtype)

    def apply(self, attn, q, k, freqs):
        return self.apply_single(attn.norm_q, q, freqs), self.apply_single(attn.norm_k, k, freqs)
