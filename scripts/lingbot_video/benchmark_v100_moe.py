"""Replay one trusted local Phase 15 capture on SM70, without a model load."""

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter

import torch
from benchmark_v100_residency import assert_device, gpu_pids, gpu_sample


def timed(fn):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    out = fn()
    end.record()
    end.synchronize()
    return out, start.elapsed_time(end)


def profile_reference(moe, tokens, ids, scales):
    from lightx2v.common.ops.moe.fused_moe import _normalize_inputs

    (tokens, ids, scales), normalize_ms = timed(lambda: _normalize_inputs(tokens, ids, scales))
    (permuted, order, _, counts), dispatch_ms = timed(lambda: moe._permute_routes(tokens, ids))
    begin = perf_counter()
    sizes = counts.cpu().tolist()
    count_ms = 1000 * (perf_counter() - begin)
    value_weights, gate_weights, down_weights = moe.fc1_weights, moe.fc1_gate_weights, moe.fc2_weights
    output = torch.empty((permuted.shape[0], moe.output_size), dtype=permuted.dtype, device=permuted.device)
    events = [[] for _ in range(3)]

    def stage(stage_index, fn):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn()
        end.record()
        events[stage_index].append((start, end))
        return result

    offset = 0
    for i, size in enumerate(sizes):
        end = offset + size
        if size:
            inp = permuted[offset:end]
            value, gate = stage(0, lambda: (torch.mm(inp, value_weights[i].t()), torch.mm(inp, gate_weights[i].t())))
            activated = stage(1, lambda: moe._activate(value, gate))
            stage(2, lambda: torch.mm(activated, down_weights[i].t(), out=output[offset:end]))
        offset = end
    torch.cuda.synchronize()
    gate_up_ms, activation_ms, down_ms = [sum(start.elapsed_time(end) for start, end in stage_events) for stage_events in events]

    def combine():
        expanded = torch.empty_like(output)
        expanded.index_copy_(0, order, output)
        routes = expanded.view(tokens.shape[0], ids.shape[1], moe.output_size)
        result = torch.bmm(scales.float().unsqueeze(1), routes.float()).squeeze(1)
        return result.to(tokens.dtype)

    combined, combine_ms = timed(combine)
    return combined, {
        "normalize_ms": normalize_ms,
        "dispatch_ms": dispatch_ms,
        "count_cpu_ms_after_dispatch_sync": count_ms,
        "gate_up_event_ms": gate_up_ms,
        "activation_event_ms": activation_ms,
        "down_event_ms": down_ms,
        "combine_ms": combine_ms,
        "counts": sizes,
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    initial = gpu_sample()
    assert_device(initial)
    if gpu_pids() or initial["used"] > 1024:
        raise RuntimeError("GPU not idle; do not run concurrent inference")
    if torch.cuda.get_device_capability(0) != (7, 0):
        raise RuntimeError("Expected SM70 GPU")
    from lightx2v.common.ops.moe.fused_moe import TorchExpertLoopFusedMoE

    data = torch.load(args.capture, map_location="cpu", weights_only=True)
    if data["format_version"] != 1:
        raise ValueError("Unknown capture version")
    tokens, ids, scales, reference, fc1, fc2, gate = (data[key].to("cuda:0") for key in ("tokens", "ids", "scales", "reference", "fc1", "fc2", "gate"))
    moe = TorchExpertLoopFusedMoE(fc1, fc2, "swiglu", fc1_gate_weight=gate)
    for _ in range(2):
        candidate = moe.apply(tokens, ids, scales)
    torch.cuda.synchronize()
    times = []
    for _ in range(5):
        candidate, elapsed = timed(lambda: moe.apply(tokens, ids, scales))
        times.append(elapsed)
    if not torch.equal(candidate, reference):
        raise RuntimeError(f"Production replay mismatch: max_abs={(candidate.float() - reference.float()).abs().max().item()}")
    detailed, breakdown = profile_reference(moe, tokens, ids, scales)
    if not torch.equal(detailed, reference):
        raise RuntimeError(f"Instrumented replay mismatch: max_abs={(detailed.float() - reference.float()).abs().max().item()}")
    counts = breakdown["counts"]
    if sum(counts) != ids.numel():
        raise RuntimeError("Expert route counts do not match actual top-k routes")
    report = {
        "capture": str(args.capture),
        "tokens": list(tokens.shape),
        "expert_count": len(counts),
        "top_k": ids.shape[1],
        "active_experts": sum(count > 0 for count in counts),
        "routes": sum(counts),
        "count_min": min(counts),
        "count_max": max(counts),
        "count_median": statistics.median(counts),
        "reference_exact": True,
        "instrumented_exact": True,
        "production_ms": times,
        "production_median_ms": statistics.median(times),
        "breakdown": breakdown,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
