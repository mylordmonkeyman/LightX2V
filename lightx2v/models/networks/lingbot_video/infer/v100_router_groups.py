"""SM70 native group scoring and masking with unchanged PyTorch top-k."""

import ctypes as ct
from pathlib import Path

import torch

LIBRARY = Path(__file__).with_name("libv100_router_groups.so")


class NativeRouterGroups:
    def __init__(self, path=None):
        self.lib = ct.CDLL(str(Path(path or LIBRARY).resolve()))
        self.score = self.lib.lingbot_v100_router_groups
        self.score.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_void_p]
        self.score.restype = ct.c_int
        self.mask = self.lib.lingbot_v100_router_mask
        self.mask.argtypes = [ct.c_void_p] * 2 + [ct.c_int, ct.c_void_p]
        self.mask.restype = ct.c_int
        self.calls = 0

    def group_scores(self, scores, bias):
        if (
            scores.ndim != 2
            or scores.shape[1] != 128
            or bias.shape != (128,)
            or scores.dtype != torch.float32
            or bias.dtype not in (torch.float32, torch.float16)
            or not scores.is_cuda
            or scores.device != bias.device
            or not scores.is_contiguous()
            or scores.device.index != torch.cuda.current_device()
        ):
            raise ValueError("Native router requires contiguous FP32 sigmoid scores and 128 FP16/FP32 correction biases")
        bias = bias.float().contiguous()
        corrected = torch.empty_like(scores)
        groups = torch.empty((scores.shape[0], 4), dtype=torch.float32, device=scores.device)
        stream = torch.cuda.current_stream(scores.device).cuda_stream
        status = self.score(scores.data_ptr(), bias.data_ptr(), corrected.data_ptr(), groups.data_ptr(), scores.shape[0], stream)
        if status:
            raise RuntimeError(f"Native router group scoring launch error {status}")
        return corrected, groups

    def __call__(self, scores, bias):
        corrected, groups = self.group_scores(scores, bias)
        selected = torch.topk(groups, k=2, dim=-1, sorted=False)[1].contiguous()
        stream = torch.cuda.current_stream(scores.device).cuda_stream
        status = self.mask(corrected.data_ptr(), selected.data_ptr(), scores.shape[0], stream)
        if status:
            raise RuntimeError(f"Native router masking launch error {status}")
        top_indices = torch.topk(corrected, k=8, dim=-1, sorted=False)[1]
        self.calls += 1
        return top_indices
