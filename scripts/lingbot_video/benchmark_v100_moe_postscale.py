"""Phase 60B: real long-video W8A16 G32 versus channelwise FP32 postscale."""

import argparse
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import benchmark_v100_attention_counters as captures
import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_moe_quants as phase60
import benchmark_v100_residency as bench

# (group size, rotate, FP32 postscale, bounded expert-local expansion)
# group=0 is channelwise. None identifies the exact FP16 baseline.
CASES = {
    "fp16": (None, False, False, False),
    "int8-g64": (64, False, False, False),
    "int8-g32": (32, False, False, False),
    "int8-g32-bounded": (32, False, False, True),
    "int8-channel": (0, False, False, False),
    "int8-channel-post": (0, False, True, False),
    "int8-channel-post-bounded": (0, False, True, True),
    "convrot-int8-channel": (0, True, False, False),
    "convrot-int8-channel-post": (0, True, True, False),
    "convrot-int8-channel-post-bounded": (0, True, True, True),
}
PAIRS = {
    "int8-g32-bounded": "int8-g32",
    "int8-channel-post": "int8-channel",
    "convrot-int8-channel-post": "convrot-int8-channel",
    "int8-channel-post-bounded": "int8-channel-post",
    "convrot-int8-channel-post-bounded": "convrot-int8-channel-post",
}
FUSED_CASES = {
    "fp16": CASES["fp16"],
    "int8-channel-post-bounded": CASES["int8-channel-post-bounded"],
    "int8-channel-fused": (0, False, True, True),
    "convrot-int8-channel-post-bounded": CASES["convrot-int8-channel-post-bounded"],
    "convrot-int8-channel-fused": (0, True, True, True),
}
FUSED_PAIRS = {
    "int8-channel-fused": "int8-channel-post-bounded",
    "convrot-int8-channel-fused": "convrot-int8-channel-post-bounded",
}
REPEATS = 5


def encode_group(weight, group):
    import torch

    if group not in (32, 64) or weight.shape[-1] % group or weight.dtype != torch.float16 or not weight.is_contiguous():
        raise ValueError("Expected contiguous FP16 weights divisible by group")
    rows = weight.view(-1, group)
    q = torch.empty_like(weight, dtype=torch.int8)
    scale = torch.empty((*weight.shape[:-1], weight.shape[-1] // group), dtype=torch.float16, device=weight.device)
    for start in range(0, rows.shape[0], 32768):
        end = min(start + 32768, rows.shape[0])
        x = rows[start:end].float()
        s = (x.abs().amax(dim=1) / 127).half()
        scale.view(-1)[start:end].copy_(s)
        denom = torch.where(s > 0, s.float(), 1.0).unsqueeze(1)
        q.view(-1, group)[start:end].copy_((x / denom).round().clamp(-127, 127).to(torch.int8))
    return q, scale


def payload_bytes(shapes, group):
    import math

    elements = sum(math.prod(s) for s in shapes)
    if group is None:
        return 2 * elements
    if group:
        return elements + 2 * elements // group
    return elements + 4 * sum(math.prod(s[:-1]) for s in shapes)


def replay(path, tokens, library, fused_replay=False):
    import torch
    from v100_moe_convrot import ConvRot
    from v100_moe_fused_w8a16 import FusedW8A16
    from v100_moe_postscale import ExpertRunner, PostScale

    from lightx2v.common.ops.moe.fused_moe import TorchExpertLoopFusedMoE
    from lightx2v.models.networks.lingbot_video.infer.v100_moe_activation_lut import NativeMoELUTActivation
    from lightx2v.models.networks.lingbot_video.infer.v100_moe_combine import NativeCombine
    from lightx2v.models.networks.lingbot_video.infer.v100_moe_dispatch import NativeMoEDispatch
    from lightx2v.models.networks.lingbot_video.infer.v100_moe_streams import ConcurrentMoEExperts

    with torch.inference_mode():
        if torch.cuda.get_device_capability() != (7, 0):
            raise RuntimeError("Expected SM70")
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["format_version"] != 1 or data["tokens"].shape != (tokens, 2048) or data["ids"].shape != (tokens, 8):
            raise RuntimeError("Unexpected real capture")
        x, ids, scales, reference = (data[k].cuda() for k in ("tokens", "ids", "scales", "reference"))
        host = [data[k].pin_memory() for k in ("fc1", "gate", "fc2")]
        del data
        shapes = [tuple(w.shape) for w in host]
        if shapes != [(128, 768, 2048), (128, 768, 2048), (128, 2048, 768)]:
            raise RuntimeError("Unexpected expert geometry")
        dispatch, combine, activation, workers = NativeMoEDispatch(), NativeCombine(), NativeMoELUTActivation(), ConcurrentMoEExperts(2)
        backend, rotation = PostScale(library), ConvRot(library)
        backend.self_test()
        rotation.self_test()
        fused_backend = FusedW8A16(library) if fused_replay else None
        if fused_backend is not None:
            fused_backend.self_test()
        matched_outputs = {}

        def copy_all(device, cpu):
            for d, h in zip(device, cpu):
                d.copy_(h, non_blocking=True)

        def timed(fn):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = fn()
            end.record()
            end.synchronize()
            return start.elapsed_time(end), result

        def run_case(name, group, rotate, post, bounded):
            fused = name in FUSED_PAIRS
            selected_backend = fused_backend if fused else backend
            selected_backend.gemm_counts.clear()
            rotator = rotation if rotate else None
            if bounded:
                # Shape/dtype-only tensors; the custom runner never reads them.
                # Avoid a hidden full FP16 metadata bank in bounded timings.
                weights = [torch.zeros(1, device="cuda", dtype=torch.float16).expand(shape) for shape in shapes]
            else:
                weights = [torch.empty(shape, device="cuda", dtype=torch.float16) for shape in shapes]
            moe = TorchExpertLoopFusedMoE(weights[0], weights[2], "swiglu", fc1_gate_weight=weights[1])
            if bounded and any(w.untyped_storage().nbytes() != 2 for layer in (moe.fc1_weights, moe.fc1_gate_weights, moe.fc2_weights) for w in layer):
                raise RuntimeError("Bounded replay retained a real FP16 expert bank")
            banks, pinned = [], []
            if group is None:
                device_payload, host_payload = weights, host
                copy_all(weights, host)
            else:
                for h in host:
                    source = h.cuda()
                    if rotator:
                        source = rotator.rotate(source, fp32=True)
                    q, s = encode_group(source, group) if group else phase60.encode_channel(source)
                    banks.append((q, s))
                    pinned.extend((q.cpu().pin_memory(), s.cpu().pin_memory()))
                    del source, q, s
                device_payload = [t for bank in banks for t in bank]
                host_payload = pinned
            torch.cuda.synchronize()
            nbytes = sum(t.numel() * t.element_size() for t in device_payload)
            if nbytes != payload_bytes(shapes, group):
                raise RuntimeError("Unexpected compressed payload")

            def unpack():
                if group is None or bounded:
                    return
                for (q, s), w in zip(banks, weights):
                    if group or post:
                        backend.expand(q, s, w, group)
                    else:
                        rotation.unpack_channel(q, s, w)

            custom = ExpertRunner(selected_backend, workers.workers, banks, rotator, post, bounded, group, fused=fused) if post or bounded else None

            def resident():
                unpack()
                inp = rotator.rotate(x) if rotator else x
                runner = custom or workers
                if rotator and custom is None:

                    def runner(*args):
                        return rotator.run_fp16(*args, workers=workers.workers)

                return moe.apply(inp, ids, scales, route_dispatch=dispatch, route_combine=combine, expert_activation=activation, expert_runner=runner)

            def staged():
                copy_all(device_payload, host_payload)
                return resident()

            if group is not None and not bounded:
                unpack()
                torch.cuda.synchronize()
                for (q, s), w in zip(banks, weights):
                    k = w.shape[-1]
                    sample = q.reshape(-1, k)[:4].float()
                    if group:
                        sample = (sample.reshape(-1, group) * s.reshape(-1, 1)[: sample.numel() // group]).reshape(4, k)
                    elif not post:
                        sample = sample * s.reshape(-1)[:4, None]
                    if not torch.equal(sample.half(), w.reshape(-1, k)[:4]):
                        raise RuntimeError(f"{name}: native expansion mismatch")
            a, b = staged(), resident()
            torch.cuda.synchronize()
            metrics = phase60.error_metrics(a, reference)
            metrics["repeat_exact"] = bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))
            if name == "fp16" and not (metrics["finite"] and metrics["exact"] and metrics["repeat_exact"]):
                raise RuntimeError("Fresh FP16 differs from authenticated production capture")
            digest = hashlib.sha256(a.cpu().numpy().tobytes()).hexdigest()
            paired_metrics = None
            if fused_replay and name in FUSED_PAIRS.values():
                matched_outputs[name] = a.cpu()
            if fused:
                matched = matched_outputs.pop(FUSED_PAIRS[name]).to(a.device)
                paired_metrics = phase60.error_metrics(a, matched)
                del matched
            del a, b
            report = {
                "output_sha256": digest,
                "quality": metrics,
                "weight_bytes": nbytes,
                "bounded": bounded,
                "rotation_group": 256 if rotate else 0,
                "fp32_postscale": post,
                "requested_gemm": "sm70_fused_wmma" if fused else "cublas_fp16_fp32_tensorop" if post else "torch_fp16",
                "expanded_weight_workspace_bytes": 0 if fused else 2 * 768 * 2048 * 2 if bounded else payload_bytes(shapes, None),
            }
            if fused:
                report["matched_kernel_quality"] = paired_metrics
                report["global_fp32_accumulator_workspace_bytes"] = 0
            if not metrics["finite"]:
                return report
            ms = {key: [] for key in ("h2d", "unpack", "resident", "staged")}
            torch.cuda.reset_peak_memory_stats()
            for _ in range(REPEATS):
                ms["h2d"].append(timed(lambda: copy_all(device_payload, host_payload))[0])
                ms["unpack"].append(timed(unpack)[0] if group is not None and not bounded else 0.0)
                elapsed, output = timed(resident)
                ms["resident"].append(elapsed)
                del output
                elapsed, output = timed(staged)
                ms["staged"].append(elapsed)
                del output
            report.update(
                samples_ms=ms,
                median_ms={key: statistics.median(values) for key, values in ms.items()},
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            )
            if post:
                report["gemm_api_calls"] = dict(selected_backend.gemm_counts)
            return report

        reports = {}
        pairs = FUSED_PAIRS if fused_replay else PAIRS
        for name, case in (FUSED_CASES if fused_replay else CASES).items():
            reports[name] = run_case(name, *case)
            if name in pairs:
                reports[name]["same_output_as_matched"] = reports[name]["output_sha256"] == reports[pairs[name]]["output_sha256"]
            print(f"{name}: {reports[name]}", flush=True)
            torch.cuda.empty_cache()
        return {"tokens": tokens, "results": reports}


def overview(results, fused_replay=False):
    runs = [row["replay"]["results"] for row in results.values()]
    out = {}
    for name in FUSED_CASES if fused_replay else CASES:
        rows = [run[name] for run in runs]
        quality = [r["quality"] for r in rows]
        record = {
            "all_finite": all(q["finite"] for q in quality),
            "all_repeat_exact": all(q["repeat_exact"] for q in quality),
            "weight_bytes": rows[0]["weight_bytes"],
            "expanded_weight_workspace_bytes": rows[0]["expanded_weight_workspace_bytes"],
        }
        if all("median_ms" in r for r in rows):
            record["median_ms"] = {key: statistics.median(r["median_ms"][key] for r in rows) for key in rows[0]["median_ms"]}
            record["max_relative_rmse"] = max((q["relative_rmse"] for q in quality if q["relative_rmse"] is not None), default=None)
            record["min_cosine"] = min(q["cosine"] for q in quality)
            for label, control in (("fp16", "fp16"), ("matched", (FUSED_PAIRS if fused_replay else PAIRS).get(name))):
                if control and all("median_ms" in run[control] for run in runs):
                    record[f"speedup_vs_{label}"] = {key: statistics.median(run[control]["median_ms"][key] / run[name]["median_ms"][key] for run in runs) for key in ("resident", "staged")}
                    if label == "matched":
                        record["matched_control"] = control
        if fused_replay and name in FUSED_PAIRS:
            matched = [r.get("matched_kernel_quality") for r in rows]
            if all(q and q.get("finite") for q in matched):
                record["max_relative_rmse_vs_matched"] = max((q["relative_rmse"] for q in matched if q["relative_rmse"] is not None), default=None)
                record["all_exact_vs_matched"] = all(q["exact"] for q in matched)
        out[name] = record
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, help="Phase 50 capture result folder")
    p.add_argument("--replay", type=Path)
    p.add_argument("--tokens", type=int)
    p.add_argument("--library", type=Path)
    p.add_argument("--fused-replay", action="store_true", help="Replay fused and matched channelwise kernels using an already built library")
    args = p.parse_args()
    if args.replay:
        if not args.tokens or not args.library:
            p.error("--tokens and --library required for replay")
        print("Phase 60B replay: " + json.dumps(replay(args.replay, args.tokens, args.library, fused_replay=args.fused_replay), allow_nan=False), flush=True)
        return
    if not args.previous:
        p.error("--previous required")
    signal.signal(signal.SIGTERM, bench.interrupted)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(bench.ROOT), CUDA_HOME="/usr/local/cuda-12.9", PROFILING_DEBUG_LEVEL="2")
    if any(k in os.environ for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("Unset OMP_NUM_THREADS and MKL_NUM_THREADS")
    if bench.command("git", "-C", str(bench.ROOT), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files have local changes")
    previous = profile.read_json(args.previous / "summary.json")
    if not previous["complete"] or previous["commit"] != phase60.PHASE50_COMMIT or previous["frames"] != 97:
        raise RuntimeError("Expected completed Phase 50 long-video capture run")
    gpu = sweep.checked_gpu(previous["gpu"]["uuid"])
    hashes = profile.validate_libraries(previous["libraries"])
    out = bench.ROOT / "reference-results" / f"performance-phase60b-long-moe-postscale-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    results = {}
    summary = {"complete": False, "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"), "frames": 97, "gpu": gpu, "libraries": hashes, "results": results}
    try:
        library = out / "libv100_moe_postscale.so"
        cmd = [
            str(Path(os.environ["CUDA_HOME"]) / "bin/nvcc"),
            "-O3",
            "-arch=sm_70",
            "-shared",
            "-Xcompiler",
            "-fPIC",
            str(Path(__file__).with_name("v100_moe_postscale.cu")),
            str(Path(__file__).with_name("v100_moe_convrot.cu")),
            "-lcublas",
            "-o",
            str(library),
        ]
        with (out / "build.log").open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        summary["postscale_sha256"] = captures.sha256_file(library)
        for prompt, (anchor, _, tokens) in profile.ANCHORS.items():
            old = previous["results"][prompt]
            generation = old["generation"]
            if not generation["accepted"] or generation["decoded_sha256"] != anchor or generation["coverage"]["tokens"] != tokens:
                raise RuntimeError(f"{prompt}: invalid original production capture")
            path = Path(old["capture"])
            if not path.is_file() or captures.sha256_file(path) != old["capture_sha256"]:
                raise RuntimeError(f"{prompt}: missing or changed Phase 50 capture: {path}")
            work = out / prompt
            work.mkdir()
            print(f"Quantization replay: {prompt}", flush=True)
            log = work / "replay.log"
            cli = [sys.executable, str(Path(__file__).resolve()), "--replay", str(path), "--tokens", str(tokens), "--library", str(library)]
            samples = bench.supervised_run(cli, log, work / "telemetry.jsonl", sweep.checked_gpu(gpu["uuid"]))
            rows = [line.removeprefix("Phase 60B replay: ") for line in log.read_text().splitlines() if line.startswith("Phase 60B replay: ")]
            if len(rows) != 1:
                raise RuntimeError("Missing unique replay result")
            results[prompt] = {"capture_sha256": old["capture_sha256"], "driver_peak_used_mib": max(s["used"] for s in samples), "replay": json.loads(rows[0])}
            sweep.write_json(out / "summary.json", summary)
        summary["overview"] = overview(results)
        summary["complete"] = True
        print(json.dumps(summary["overview"], indent=2), flush=True)
    except BaseException as error:
        summary["error"] = str(error)
        raise
    finally:
        sweep.write_json(out / "summary.json", summary)
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
