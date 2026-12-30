"""Phase 15B: probe actual variable-M FP16 cuBLAS grouped GEMMs on SM70."""

import argparse
import ctypes as ct
import json
import os
import statistics
from pathlib import Path

import torch
from benchmark_v100_moe import timed
from benchmark_v100_residency import assert_device, gpu_pids, gpu_sample

# CUDA 12 cublas_api.h / library_types.h enumerants.
OP_N, OP_T, R_16F, COMPUTE_32F = 0, 1, 2, 68


def route_layout(sizes, weights_base, input_base, output_base, in_features, out_features):
    """Build nonoverlapping contiguous FP16 matrix addresses; skip empty experts."""
    groups = []
    offset = 0
    for expert, size in enumerate(sizes):
        if size:
            groups.append(
                (
                    size,
                    weights_base + 2 * expert * in_features * out_features,
                    input_base + 2 * offset * in_features,
                    output_base + 2 * offset * out_features,
                )
            )
        offset += size
    return groups


class GroupedBLAS:
    def __init__(self):
        # After the reference CUDA matmuls, reuse the cuBLAS already mapped by
        # this PyTorch process rather than accidentally loading another toolkit.
        paths = set()
        for line in Path("/proc/self/maps").read_text().splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and "/libcublas.so." in fields[5]:
                paths.add(fields[5])
        if len(paths) != 1:
            raise RuntimeError(f"Expected one loaded cuBLAS library, got {sorted(paths)}")
        self.path = paths.pop()
        self.lib = ct.CDLL(self.path)
        self.handle = ct.c_void_p()
        ptr, integer = ct.c_void_p, ct.c_int
        self.lib.cublasCreate_v2.argtypes = [ct.POINTER(ptr)]
        self.lib.cublasDestroy_v2.argtypes = [ptr]
        self.lib.cublasSetStream_v2.argtypes = [ptr, ptr]
        self.lib.cublasGetVersion_v2.argtypes = [ptr, ct.POINTER(integer)]
        self.gemm = self.lib.cublasGemmGroupedBatchedEx
        self.gemm.argtypes = [ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, integer, ptr, ptr, integer, ptr, ptr, ptr, integer, ptr, integer, ptr, integer]
        self.gemm.restype = integer
        self.check(self.lib.cublasCreate_v2(ct.byref(self.handle)), "create")
        try:
            version = integer()
            self.check(self.lib.cublasGetVersion_v2(self.handle, ct.byref(version)), "version")
            self.version = version.value
            self.check(self.lib.cublasSetStream_v2(self.handle, torch.cuda.current_stream().cuda_stream), "set stream")
        except Exception:
            self.close()
            raise

    @staticmethod
    def check(status, where):
        if status:
            raise RuntimeError(f"cuBLAS {where} returned status {status}")

    def close(self):
        if self.handle.value:
            self.lib.cublasDestroy_v2(self.handle)
            self.handle = ct.c_void_p()

    def project(self, inp, weights, sizes):
        experts, out_features, in_features = weights.shape
        if experts != len(sizes) or inp.shape != (sum(sizes), in_features):
            raise ValueError("Invalid expert/input shape")
        if any(x.dtype != torch.float16 or not x.is_contiguous() or x.device != inp.device for x in (inp, weights)):
            raise ValueError("Expected contiguous FP16 weights and input on the same GPU")
        result = torch.empty((inp.shape[0], out_features), device=inp.device, dtype=inp.dtype)
        groups = route_layout(sizes, weights.data_ptr(), inp.data_ptr(), result.data_ptr(), in_features, out_features)
        n, a, b, c = zip(*groups)
        count = len(groups)

        def ints(values):
            return (ct.c_int * count)(*values)

        def floats(value):
            return (ct.c_float * count)(*([value] * count))

        # Matrix-pointer arrays live on the GPU; dimension and scalar arrays
        # live on the CPU. All allocations and launches use the same stream.
        pointers = torch.tensor([a, b, c], dtype=torch.int64, device=inp.device)
        pa, pb, pc = (row.data_ptr() for row in pointers)
        # Row-major X @ W.T is column-major W @ X with transa=T.
        self.check(
            self.gemm(
                self.handle,
                ints([OP_T] * count),
                ints([OP_N] * count),
                ints([out_features] * count),
                ints(n),
                ints([in_features] * count),
                floats(1.0),
                pa,
                R_16F,
                ints([in_features] * count),
                pb,
                R_16F,
                ints([in_features] * count),
                floats(0.0),
                pc,
                R_16F,
                ints([out_features] * count),
                count,
                ints([1] * count),
                COMPUTE_32F,
            ),
            "grouped GEMM",
        )
        return result


def grouped_apply(blas, moe, tokens, ids, scales, fc1, fc2, gate):
    from lightx2v.common.ops.moe.fused_moe import _normalize_inputs

    tokens, ids, scales = _normalize_inputs(tokens, ids, scales)
    permuted, order, _, counts = moe._permute_routes(tokens, ids)
    sizes = counts.cpu().tolist()
    value = blas.project(permuted, fc1, sizes)
    gating = blas.project(permuted, gate, sizes)
    activated = moe._activate(value, gating)
    del value, gating
    output = blas.project(activated, fc2, sizes)
    del activated
    expanded = torch.empty_like(output)
    expanded.index_copy_(0, order, output)
    routes = expanded.view(tokens.shape[0], ids.shape[1], moe.output_size)
    return torch.bmm(scales.unsqueeze(1), routes.float()).squeeze(1).to(tokens.dtype)


def benchmark(fn, reference):
    # Measure baseline and candidate independently, including route dispatch,
    # host count transfer, pointer construction, activation and combine.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        result = fn()
        del result
    torch.cuda.synchronize()
    times = []
    for _ in range(5):
        result, elapsed = timed(fn)
        times.append(elapsed)
        if len(times) < 5:
            del result
    peak_allocated = torch.cuda.max_memory_allocated() / 2**20
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20
    exact = torch.equal(result, reference)
    delta = result.float() - reference.float()
    finite = bool(torch.isfinite(result).all().item())
    metrics = {
        "times_ms": times,
        "median_ms": statistics.median(times),
        "exact": exact,
        "finite": finite,
        "different_elements": int(torch.count_nonzero(delta).item()),
        "total_elements": result.numel(),
        "max_abs": delta.abs().max().item() if finite else None,
        "rmse": delta.square().mean().sqrt().item() if finite else None,
        "peak_allocated_mib": peak_allocated,
        "peak_reserved_mib": peak_reserved,
    }
    return metrics


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--report", required=True, type=Path)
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
    report = {"capture": str(args.capture), "torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu_initial": initial}
    report["baseline"] = benchmark(lambda: moe.apply(tokens, ids, scales), reference)
    if not report["baseline"]["exact"]:
        raise RuntimeError("Baseline does not match captured output")
    blas = None
    try:
        blas = GroupedBLAS()
        report.update(cublas_path=blas.path, cublas_version=blas.version)
        report["grouped"] = benchmark(lambda: grouped_apply(blas, moe, tokens, ids, scales, fc1, fc2, gate), reference)
        report["speedup"] = report["baseline"]["median_ms"] / report["grouped"]["median_ms"]
        report["status"] = "measured"
    except (AttributeError, OSError, RuntimeError, ValueError) as exc:
        report["status"] = "candidate_failed"
        report["error"] = str(exc)
    finally:
        # Preserve even unsupported-architecture failures as diagnostic data.
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if blas is not None:
            blas.close()
    report["gpu_final"] = gpu_sample()
    report["foreign_pids_at_end"] = sorted(gpu_pids() - {os.getpid()})
    report["uncontended_endpoint_checks"] = not report["foreign_pids_at_end"] and report["gpu_final"]["temp"] < 85
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
