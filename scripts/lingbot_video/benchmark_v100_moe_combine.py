"""Phase 15C: replay an SM70 fused weighted gather on real routed expert outputs."""

import argparse
import ctypes as ct
import json
import os
from pathlib import Path

import torch
from benchmark_v100_grouped_moe import benchmark
from benchmark_v100_residency import assert_device, gpu_pids, gpu_sample

MODES = ("sequential_fma", "sequential_mul_add", "balanced_tree", "four_partial_fma")


class NativeCombine:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path.resolve()))
        self.call = self.lib.lingbot_v100_combine
        self.call.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_int, ct.c_void_p]
        self.call.restype = ct.c_int

    def __call__(self, permuted, order, scales, mode):
        tokens, topk = scales.shape
        if topk != 8 or permuted.shape != (tokens * 8, 2048) or order.shape != (tokens * 8,):
            raise ValueError("Pilot requires hidden=2048, top-k=8")
        for tensor, dtype in ((permuted, torch.float16), (order, torch.int64), (scales, torch.float32)):
            if tensor.dtype != dtype or not tensor.is_contiguous() or tensor.device != permuted.device or not tensor.is_cuda:
                raise ValueError("Unexpected combine tensor layout")
        inverse = torch.empty_like(order, dtype=torch.int32)
        output = torch.empty((tokens, 2048), dtype=permuted.dtype, device=permuted.device)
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
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"Native combine CUDA launch error {status}")
        return output


def reference_combine(permuted, order, scales):
    expanded = torch.empty_like(permuted)
    expanded.index_copy_(0, order, permuted)
    routes = expanded.view(*scales.shape, permuted.shape[-1])
    return torch.bmm(scales.unsqueeze(1), routes.float()).squeeze(1).to(permuted.dtype)


def routed_experts(moe, tokens, ids, scales):
    from lightx2v.common.ops.moe.fused_moe import _normalize_inputs

    tokens, ids, scales = _normalize_inputs(tokens, ids, scales)
    permuted, order, experts, counts = moe._permute_routes(tokens, ids)
    output = moe._run_experts(permuted, experts, counts)
    return output, order, scales


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    initial = gpu_sample()
    assert_device(initial)
    if gpu_pids() or initial["used"] > 1024:
        raise RuntimeError("GPU not idle")
    if torch.cuda.get_device_capability(0) != (7, 0):
        raise RuntimeError("Expected SM70")
    from lightx2v.common.ops.moe.fused_moe import TorchExpertLoopFusedMoE

    data = torch.load(args.capture, map_location="cpu", weights_only=True)
    if data["format_version"] != 1:
        raise ValueError("Unknown capture version")
    tokens, ids, scales, reference, fc1, fc2, gate = (data[key].to("cuda:0") for key in ("tokens", "ids", "scales", "reference", "fc1", "fc2", "gate"))
    moe = TorchExpertLoopFusedMoE(fc1, fc2, "swiglu", fc1_gate_weight=gate)
    native = NativeCombine(args.library)
    report = {"capture": str(args.capture), "torch": str(torch.__version__), "gpu_initial": initial}

    def save():
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    report["baseline_full"] = benchmark(lambda: moe.apply(tokens, ids, scales), reference)
    if not report["baseline_full"]["exact"]:
        raise RuntimeError("Baseline does not match capture")
    permuted, order, weights = routed_experts(moe, tokens, ids, scales)
    report["baseline_combine"] = benchmark(lambda: reference_combine(permuted, order, weights), reference)
    if not report["baseline_combine"]["exact"]:
        raise RuntimeError("Isolated reference combine does not match capture")
    report["modes"] = {}
    save()
    for mode, name in enumerate(MODES):
        report["modes"][name] = benchmark(lambda: native(permuted, order, weights, mode), reference)
        save()
    # Release isolated intermediate buffers before full-call comparisons.
    del permuted, order, weights
    exact = [i for i, name in enumerate(MODES) if report["modes"][name]["exact"]]
    finite = [i for i, name in enumerate(MODES) if report["modes"][name]["finite"]]
    candidates = exact or finite
    if candidates:
        best = min(candidates, key=lambda i: report["modes"][MODES[i]]["median_ms"])
        report["selected"] = MODES[best]
        report["selected_exact_in_isolation"] = bool(exact)
        report["native_full"] = benchmark(lambda: native(*routed_experts(moe, tokens, ids, scales), best), reference)
        report["full_speedup"] = report["baseline_full"]["median_ms"] / report["native_full"]["median_ms"]
    else:
        report["selected"] = None
    report["gpu_final"] = gpu_sample()
    report["foreign_pids_at_end"] = sorted(gpu_pids() - {os.getpid()})
    report["uncontended_endpoint_checks"] = not report["foreign_pids_at_end"] and report["gpu_final"]["temp"] < 85
    save()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
