"""Phase 51: replay real long routed MoE on independent CUDA streams."""

import argparse
import json
import os
import re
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

NAMES = ("production", "streams-2", "streams-4")
PHASE50_COMMIT = "b2421a29a3c0c9586b0af6851db267d9024f728f"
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
        streams = [torch.cuda.Stream() for _ in range(4)]
        original = production._run_experts
        dispatch, combine, activation = NativeMoEDispatch(), NativeCombine(), NativeMoELUTActivation()

        def concurrent_experts(permuted, unused, counts, expert_activation):
            # Native dispatch writes on the caller stream. The counts copy
            # also synchronizes that stream; explicit waits cover the input,
            # weights, activation table and output allocation.
            result = torch.empty((permuted.shape[0], production.output_size), dtype=permuted.dtype, device=permuted.device)
            sizes = counts.cpu().tolist()
            parent = torch.cuda.current_stream()
            workers = streams[: int(current[-1])]
            for worker in workers:
                worker.wait_stream(parent)
            start = 0
            try:
                for i, count in enumerate(sizes):
                    end = start + count
                    if count:
                        # Distinct output slices; every GEMM, layout and
                        # activation is identical to the production loop.
                        with torch.cuda.stream(workers[i % len(workers)]):
                            inp = permuted[start:end]
                            projected = torch.mm(inp, fc1[i].t())
                            g = torch.mm(inp, gate[i].t())
                            act = expert_activation(projected, g)
                            torch.mm(act, fc2[i].t(), out=result[start:end])
                            # Release intermediates on their allocating stream.
                            del projected, g, act
                    start = end
            finally:
                # All parent allocations stay live until every worker's
                # accesses are ordered before subsequent parent-stream work.
                for worker in workers:
                    parent.wait_stream(worker)
            return result

        def invoke(name):
            nonlocal current
            current = name
            production._run_experts = original if name == "production" else concurrent_experts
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
                "max_abs": float(delta.max()) if torch.isfinite(delta).all() else None,
                "rmse": float(delta.square().mean().sqrt()) if torch.isfinite(delta).all() else None,
                "ms": [],
                "peak_extra_allocated_mib": [],
                "absolute_peak_allocated_mib": [],
                "shared_process_peak_reserved_mib": [],
                "timed_exact": [],
                "timed_finite": [],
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
                reports[name]["absolute_peak_allocated_mib"].append(torch.cuda.max_memory_allocated() / 2**20)
                reports[name]["shared_process_peak_reserved_mib"].append(torch.cuda.max_memory_reserved() / 2**20)
                reports[name]["timed_exact"].append(bool(torch.equal(output.view(torch.int16), reference.view(torch.int16))))
                reports[name]["timed_finite"].append(bool(torch.isfinite(output).all()))
                del output
        for name in valid:
            reports[name]["median_ms"] = statistics.median(reports[name]["ms"])
        if not all(reports["production"]["timed_exact"]):
            raise RuntimeError("Production changed during timing")
        print(
            "Phase 51 replay: "
            + json.dumps(
                {
                    "tokens": tokens,
                    "weight_shapes": [list(fc1.shape), list(fc2.shape)],
                    "route_counts": torch.bincount(ids.flatten().long(), minlength=128).tolist(),
                    "results": reports,
                }
            ),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, help="Completed Phase 50 result directory")
    p.add_argument("--replay", type=Path)
    p.add_argument("--tokens", type=int)
    args = p.parse_args()
    if args.replay:
        replay(args.replay, args.tokens)
        return
    if not args.previous:
        p.error("--previous is required")
    signal.signal(signal.SIGTERM, bench.interrupted)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(bench.ROOT), CUDA_HOME="/usr/local/cuda-12.9", PROFILING_DEBUG_LEVEL="2")
    os.environ.pop("LINGBOT_EXTERNAL_ATTENTION_ADAPTER", None)
    if any(key in os.environ for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("Unset OMP_NUM_THREADS and MKL_NUM_THREADS")
    if bench.command("git", "-C", str(bench.ROOT), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files have local changes")
    previous = profile.read_json(args.previous / "summary.json")
    if not previous["complete"] or previous["commit"] != PHASE50_COMMIT or previous["frames"] != 97:
        raise RuntimeError("Expected the completed Phase 50 long-video capture run")
    gpu = sweep.checked_gpu(previous["gpu"]["uuid"])
    hashes = profile.validate_libraries(previous["libraries"])
    out = bench.ROOT / "reference-results" / f"performance-phase51-long-moe-streams-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    results = {}
    summary = {
        "complete": False,
        "frames": 97,
        "gpu": gpu,
        "libraries": hashes,
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "source": str(args.previous.resolve()),
        "results": results,
    }
    try:
        for prompt, (expected, _, tokens) in profile.ANCHORS.items():
            old = previous["results"][prompt]
            generation = old["generation"]
            if not generation["accepted"] or generation["decoded_sha256"] != expected or generation["coverage"]["tokens"] != tokens:
                raise RuntimeError(f"{prompt}: invalid original production capture")
            path = Path(old["capture"])
            if not path.is_file() or captures.sha256_file(path) != old["capture_sha256"]:
                raise RuntimeError(f"{prompt}: missing or changed Phase 50 capture: {path}")
            work = out / prompt
            work.mkdir()
            print(f"Replaying actual long-video routed MoE: {prompt}", flush=True)
            record = results[prompt] = {"capture": str(path), "capture_sha256": old["capture_sha256"], "control_decoded_sha256": expected}
            log = work / "replay.log"
            cli = [sys.executable, str(Path(__file__).resolve()), "--replay", str(path), "--tokens", str(tokens)]
            bench.supervised_run(cli, log, work / "replay-telemetry.jsonl", sweep.checked_gpu(gpu["uuid"]))
            rows = re.findall(r"Phase 51 replay: (.+)", log.read_text())
            if len(rows) != 1:
                raise RuntimeError("Missing unique replay result")
            record["replay"] = json.loads(rows[0])
            if record["replay"]["tokens"] != tokens:
                raise RuntimeError("Replay token count changed")
            sweep.write_json(out / "summary.json", summary)
        overview = {}
        for name in NAMES[1:]:
            pairs = [item["replay"]["results"] for item in results.values()]
            ratios = [pair["production"]["median_ms"] / pair[name]["median_ms"] for pair in pairs if "median_ms" in pair[name]]
            overview[name] = {
                "paired_speedups": ratios,
                "all_three_faster": len(ratios) == 3 and all(value > 1 for value in ratios),
                "median_speedup": statistics.median(ratios) if ratios else None,
                "all_three_exact": all(pair[name]["exact"] and pair[name]["repeat_exact"] and len(pair[name]["timed_exact"]) == REPEATS and all(pair[name]["timed_exact"]) for pair in pairs),
                "all_three_finite": all(pair[name]["finite"] and len(pair[name]["timed_finite"]) == REPEATS and all(pair[name]["timed_finite"]) for pair in pairs),
            }
        summary["overview"] = overview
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
