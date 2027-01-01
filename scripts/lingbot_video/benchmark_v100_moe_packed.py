"""Phase 50: real long routed-MoE captures; packed gate/value GEMM replay."""

import argparse
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import benchmark_v100_attention_counters as captures
import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_residency as bench

NAMES = ("production", "packed-row", "packed-transposed")
REPEATS = 9


def replay(path, tokens):
    import torch

    from lightx2v.common.ops.moe.fused_moe import TorchExpertLoopFusedMoE
    from lightx2v.models.networks.lingbot_video.infer.v100_moe_activation_lut import NativeMoELUTActivation
    from lightx2v.models.networks.lingbot_video.infer.v100_moe_combine import NativeCombine
    from lightx2v.models.networks.lingbot_video.infer.v100_moe_dispatch import NativeMoEDispatch

    with torch.inference_mode():
        if torch.cuda.get_device_capability() != (7, 0):
            raise RuntimeError("Expected SM70")
        data = torch.load(path, map_location="cpu", weights_only=True)
        x, ids, scales, reference, fc1, gate, fc2 = (data[key].to("cuda") for key in ("tokens", "ids", "scales", "reference", "fc1", "gate", "fc2"))
        if data["format_version"] != 1:
            raise RuntimeError("Unknown capture format")
        del data
        if x.shape != (tokens, 2048) or ids.shape != (tokens, 8) or fc1.shape[0] != 128 or fc1.shape != gate.shape:
            raise RuntimeError("Unexpected real routed capture geometry")
        production = TorchExpertLoopFusedMoE(fc1, fc2, "swiglu", fc1_gate_weight=gate)
        packed = torch.cat((fc1, gate), dim=1)
        width = fc1.shape[1]
        original = production._run_experts
        dispatch, combine, activation = NativeMoEDispatch(), NativeCombine(), NativeMoELUTActivation()

        def packed_experts(permuted, unused, counts, expert_activation):
            result = torch.empty((permuted.shape[0], production.output_size), dtype=permuted.dtype, device=permuted.device)
            start = 0
            for i, count in enumerate(counts.cpu().tolist()):
                end = start + count
                if count:
                    inp = permuted[start:end]
                    if current == "packed-row":
                        both = torch.mm(inp, packed[i].t())
                        value, g = (part.contiguous() for part in both.split(width, dim=1))
                        act = expert_activation(value, g)
                    else:
                        both = torch.mm(packed[i], inp.t())
                        value, g = both.split(width, dim=0)
                        act = expert_activation(value, g).t()
                    torch.mm(act, fc2[i].t(), out=result[start:end])
                start = end
            return result

        def invoke(name):
            nonlocal current
            current = name
            production._run_experts = original if name == "production" else packed_experts
            return production.apply(x, ids, scales, route_dispatch=dispatch, route_combine=combine, expert_activation=activation)

        current = "production"
        reports = {}
        for name in NAMES:
            output = invoke(name)
            again = invoke(name)
            delta = (output.float() - reference.float()).abs()
            reports[name] = {
                "finite": bool(torch.isfinite(output).all() and torch.isfinite(again).all()),
                "exact": bool(torch.equal(output.view(torch.int16), reference.view(torch.int16))),
                "repeat_exact": bool(torch.equal(output.view(torch.int16), again.view(torch.int16))),
                "different_elements": int((output.view(torch.int16) != reference.view(torch.int16)).sum()),
                "elements": output.numel(),
                "max_abs": float(delta.max()),
                "rmse": float(delta.square().mean().sqrt()),
                "ms": [],
                "peak_extra_allocated_mib": [],
            }
            del output, again, delta
        if not all(reports["production"][key] for key in ("finite", "exact", "repeat_exact")):
            raise RuntimeError("Native production replay differs from captured output")
        valid = [name for name in NAMES if reports[name]["finite"]]
        for i in range(REPEATS):
            for name in valid[i % len(valid) :] + valid[: i % len(valid)]:
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                output = invoke(name)
                end.record()
                end.synchronize()
                reports[name]["ms"].append(start.elapsed_time(end))
                reports[name]["peak_extra_allocated_mib"].append((torch.cuda.max_memory_allocated() - base) / 2**20)
                del output
        for name in valid:
            reports[name]["median_ms"] = statistics.median(reports[name]["ms"])
        print(
            "Phase 50 replay: "
            + json.dumps(
                {
                    "tokens": tokens,
                    "weight_shapes": [list(fc1.shape), list(fc2.shape)],
                    "packed_weight_bytes": packed.numel() * packed.element_size(),
                    "route_counts": torch.bincount(ids.flatten().long(), minlength=128).tolist(),
                    "results": reports,
                }
            ),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", type=Path)
    p.add_argument("--replay", type=Path)
    p.add_argument("--tokens", type=int)
    args = p.parse_args()
    if args.replay:
        replay(args.replay, args.tokens)
        return
    if not args.control:
        p.error("--control is required")
    signal.signal(signal.SIGTERM, bench.interrupted)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(bench.ROOT), CUDA_HOME="/usr/local/cuda-12.9", PROFILING_DEBUG_LEVEL="2")
    os.environ.pop("LINGBOT_EXTERNAL_ATTENTION_ADAPTER", None)
    if any(key in os.environ for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("Unset OMP_NUM_THREADS and MKL_NUM_THREADS")
    if bench.command("git", "-C", str(bench.ROOT), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files have local changes")
    previous = profile.read_json(args.control / "summary.json")
    gpu = sweep.checked_gpu(previous["gpu"]["uuid"])
    if sorted(os.sched_getaffinity(0)) != previous["cpu_affinity"]:
        raise RuntimeError("CPU affinity changed since Phase 44")
    hashes = profile.validate_libraries(previous["libraries"])
    out = bench.ROOT / "reference-results" / f"performance-phase50-long-moe-packed-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    inputs = out.with_name("." + out.name + "-captures")
    inputs.mkdir()
    if shutil.disk_usage(out.parent).free < 8 * 2**30:
        raise RuntimeError("Need at least 8 GiB free disk space for routed captures")
    results = {}
    summary = {"complete": False, "frames": 97, "gpu": gpu, "libraries": hashes, "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"), "results": results}
    try:
        for prompt in profile.ANCHORS:
            config, request, control = profile.validate_reference(args.control, previous, prompt)
            path = inputs / f"{prompt}.pt"
            work = out / prompt
            print(f"Capturing actual long-video routed MoE: {prompt}", flush=True)
            generation = sweep.run_one(work / "generation", dict(config, lingbot_moe_capture_path=str(path)), request, sweep.CONTROL, gpu, control)
            if not generation["accepted"] or not path.is_file():
                raise RuntimeError(f"{prompt}: invalid production capture")
            record = results[prompt] = {"generation": generation, "capture": str(path), "capture_sha256": captures.sha256_file(path)}
            sweep.write_json(out / "summary.json", summary)
            log = work / "replay.log"
            tokens = control["coverage"]["tokens"]
            cli = [sys.executable, str(Path(__file__).resolve()), "--replay", str(path), "--tokens", str(tokens)]
            bench.supervised_run(cli, log, work / "replay-telemetry.jsonl", sweep.checked_gpu(gpu["uuid"]))
            rows = re.findall(r"Phase 50 replay: (.+)", log.read_text())
            if len(rows) != 1:
                raise RuntimeError("Missing unique replay result")
            record["replay"] = json.loads(rows[0])
            sweep.write_json(out / "summary.json", summary)
        summary["complete"] = True
    except BaseException as error:
        summary["error"] = str(error)
        raise
    finally:
        sweep.write_json(out / "summary.json", summary)
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
