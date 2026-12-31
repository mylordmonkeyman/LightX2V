"""Replay actual QKV projections and compare prepacked GEMMs on SM70."""

import argparse
import json
import statistics
from pathlib import Path

import torch
from benchmark_v100_moe import timed
from benchmark_v100_residency import assert_device, gpu_pids, gpu_sample


def project(tokens, weight, bias):
    output = torch.empty((tokens.shape[0], weight.shape[1]), device=tokens.device, dtype=tokens.dtype)
    if bias is None:
        return torch.mm(tokens, weight, out=output)
    return torch.addmm(bias, tokens, weight, out=output)


def measure(fn, references):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(10):
        result, elapsed = timed(fn)
        times.append(elapsed)
        if i != 9:
            del result
    peak = torch.cuda.max_memory_allocated() / 2**20
    per_projection = {}
    for name, value, reference in zip(("q", "k", "v"), result, references):
        delta = value.float() - reference.float()
        finite = bool(torch.isfinite(value).all().item())
        per_projection[name] = dict(
            exact=bool(torch.equal(value, reference)),
            finite=finite,
            differing_elements=int(torch.count_nonzero(delta).item()),
            total_elements=value.numel(),
            max_abs=delta.abs().max().item() if finite else None,
            rmse=delta.square().mean().sqrt().item() if finite else None,
            stride=list(value.stride()),
        )
    return dict(
        times_ms=times,
        median_ms=statistics.median(times),
        exact=all(record["exact"] for record in per_projection.values()),
        peak_allocated_mib=peak,
        projections=per_projection,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    initial = gpu_sample()
    assert_device(initial)
    if gpu_pids() or initial["used"] > 1024 or torch.cuda.get_device_capability(0) != (7, 0):
        raise RuntimeError("Expected idle SM70 GPU")
    data = torch.load(args.capture, map_location="cpu", weights_only=True)
    if data["format_version"] != 1:
        raise ValueError("Unknown capture format")

    def cuda(key):
        tensor = data[key]
        if tensor is None:
            return None
        result = tensor.to("cuda:0")
        if result.stride() != tensor.stride():
            raise ValueError(f"GPU replay changed strides: {key}")
        return result

    tokens = cuda("tokens")
    weights = [cuda(name + "_weight") for name in ("q", "k", "v")]
    biases = [cuda(name + "_bias") for name in ("q", "k", "v")]
    references = [cuda(name + "_reference") for name in ("q", "k", "v")]
    if any(w.dtype != torch.float16 or w.shape != (tokens.shape[1], tokens.shape[1]) for w in weights):
        raise ValueError("Expected homogeneous square FP16 weights")
    report = {"capture": str(args.capture), "tokens": list(tokens.shape), "weight_strides": [list(w.stride()) for w in weights], "gpu_initial": initial}
    report["separate"] = measure(lambda: tuple(project(tokens, w, b) for w, b in zip(weights, biases)), references)
    if not report["separate"]["exact"]:
        raise RuntimeError("Separate GEMMs failed capture parity")
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    # Concatenation happens outside the measured region; production would
    # prepack on CPU after merged LoRA, not duplicate weights on every block.
    bias = None
    if any(b is not None for b in biases):
        bias = torch.cat([b if b is not None else w.new_zeros(w.shape[1]) for w, b in zip(weights, biases)])
    layouts = {
        "column_major": lambda: torch.cat([w.t() for w in weights], dim=0).contiguous().t(),
        "row_major": lambda: torch.cat(weights, dim=1).contiguous(),
    }
    report["fused"] = {}
    for layout, pack in layouts.items():
        weight = pack()
        for contiguous in (False, True):

            def apply():
                pieces = project(tokens, weight, bias).split(tokens.shape[1], dim=1)
                return tuple(piece.contiguous() for piece in pieces) if contiguous else pieces

            name = f"{layout}_{'contiguous' if contiguous else 'views'}"
            report["fused"][name] = measure(apply, references)
            report["fused"][name]["speedup"] = report["separate"]["median_ms"] / report["fused"][name]["median_ms"]
            args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        del weight
    report["gpu_final"] = gpu_sample()
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
