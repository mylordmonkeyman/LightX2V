"""Phase 60: real long-video routed MoE weight-only, W8A8 and ConvRot quantization screening."""

import argparse
import ctypes as ct
import json
import math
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
import benchmark_v100_residency as bench

WEIGHT_ONLY_NAMES = ("fp16", "int8-g64", "int4-g64", "nf4-g64")
W8A8_NAME = "w8a8-int8-channel-token"
CHANNEL_NAME = "int8-channel"
ROTATED_BASES = (CHANNEL_NAME, "int8-g64", "int4-g64", W8A8_NAME)
NAMES = ("fp16", "int8-g64", "convrot-int8-g64", "int4-g64", "convrot-int4-g64", "nf4-g64", CHANNEL_NAME, "convrot-" + CHANNEL_NAME, W8A8_NAME, "convrot-" + W8A8_NAME)
PHASE50_COMMIT = "b2421a29a3c0c9586b0af6851db267d9024f728f"
GROUP = 64
REPEATS = 5
NF4 = (-1.0, -0.6961928, -0.52507305, -0.39491749, -0.28444138, -0.18477343, -0.09105004, 0.0, 0.0795803, 0.1609302, 0.2461123, 0.33791524, 0.44070983, 0.562617, 0.72295684, 1.0)


def packed_bytes(elements, name):
    if name not in WEIGHT_ONLY_NAMES or elements <= 0 or elements % GROUP:
        raise ValueError("Expected known format and full groups")
    return elements * 2 if name == "fp16" else elements // (1 if name == "int8-g64" else 2) + elements // GROUP * 2


def weight_payload_bytes(shapes, name):
    name = name.removeprefix("convrot-")
    elements = sum(math.prod(shape) for shape in shapes)
    if name in (CHANNEL_NAME, W8A8_NAME):
        # One signed byte per weight and one FP32 scale per output channel.
        return elements + 4 * sum(math.prod(shape[:-1]) for shape in shapes)
    return packed_bytes(elements, name)


def encode(weight, name):
    """Quantize per output-row contiguous group, using the *stored* FP16 scale."""
    import torch

    if name not in WEIGHT_ONLY_NAMES[1:] or weight.shape[-1] % GROUP or not weight.is_contiguous() or weight.dtype not in (torch.float16, torch.float32):
        raise ValueError("Expected contiguous FP16/FP32 weights with complete input-axis groups")
    groups = weight.view(-1, GROUP)
    mode = WEIGHT_ONLY_NAMES.index(name) - 1
    codes = torch.empty(groups.shape[0] * (GROUP if mode == 0 else GROUP // 2), device=weight.device, dtype=torch.int8 if mode == 0 else torch.uint8)
    scales = torch.empty(groups.shape[0], device=weight.device, dtype=torch.float16)
    table = torch.tensor(NF4, device=weight.device, dtype=torch.float32)
    bounds = (table[:-1] + table[1:]) / 2
    for start in range(0, groups.shape[0], 32768):
        end = min(start + 32768, groups.shape[0])
        x = groups[start:end].float()
        divisor = 127 if mode == 0 else 7 if mode == 1 else 1
        scale = (x.abs().amax(dim=1) / divisor).half()
        scales[start:end].copy_(scale)
        denom = scale.float().unsqueeze(1)
        normalized = x / torch.where(denom > 0, denom, 1.0)
        if mode == 0:
            q = normalized.round().clamp(-127, 127).to(torch.int8)
            codes[start * GROUP : end * GROUP].copy_(q.flatten())
        else:
            q = (normalized.round().clamp(-7, 7) + 7).to(torch.uint8) if mode == 1 else torch.bucketize(normalized.contiguous(), bounds, out_int32=True).to(torch.uint8)
            packed = q[:, 0::2] | (q[:, 1::2] << 4)
            codes[start * (GROUP // 2) : end * (GROUP // 2)].copy_(packed.flatten())
    return codes, scales


def encode_channel(weight):
    """Shared offline per-output-channel scale for matched ConvRot and plain pilots."""
    import torch

    if not weight.is_contiguous() or weight.dtype not in (torch.float16, torch.float32):
        raise ValueError("Expected contiguous floating expert weights")
    rows = weight.view(-1, weight.shape[-1])
    q = torch.empty_like(weight, dtype=torch.int8)
    scales = torch.empty(weight.shape[:-1], dtype=torch.float32, device=weight.device)
    for start in range(0, rows.shape[0], 8192):
        end = min(start + 8192, rows.shape[0])
        x = rows[start:end].float()
        scale = x.abs().amax(dim=1) / 127
        scales.view(-1)[start:end].copy_(scale)
        denom = torch.where(scale > 0, scale, 1.0).unsqueeze(1)
        q.view_as(rows)[start:end].copy_((x / denom).round().clamp(-127, 127).to(torch.int8))
    return q, scales


def reference_unpack(codes, scales, name):
    import torch

    if name == "int8-g64":
        values = codes.float()
    else:
        indices = torch.stack((codes & 15, codes >> 4), dim=1).flatten()
        if name == "int4-g64":
            values = indices.float() - 7
        else:
            values = torch.tensor(NF4, device=codes.device, dtype=torch.float32)[indices.long()]
    return (values.view(-1, GROUP) * scales.float().unsqueeze(1)).half().flatten()


class Dequant:
    def __init__(self, library):
        import torch

        self.lib = ct.CDLL(str(library))
        self.call = self.lib.lingbot_v100_moe_weight_dequant
        self.call.argtypes = [ct.c_void_p] * 4 + [ct.c_int64, ct.c_int, ct.c_void_p]
        self.call.restype = ct.c_int
        self.table = torch.tensor(NF4, dtype=torch.float32, device="cuda")

    def __call__(self, codes, scales, out, name):
        import torch

        status = self.call(codes.data_ptr(), scales.data_ptr(), self.table.data_ptr(), out.data_ptr(), out.numel(), WEIGHT_ONLY_NAMES.index(name) - 1, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"SM70 dequant launch error: {status}")


def error_metrics(output, reference):
    import torch

    x, y = output.float(), reference.float()
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        return {"finite": False}
    delta = x - y
    mse = delta.square().mean().item()
    ref_mse = y.square().mean().item()
    return {
        "finite": True,
        "exact": bool(torch.equal(output.view(torch.int16), reference.view(torch.int16))),
        "mae": delta.abs().mean().item(),
        "max_abs": delta.abs().max().item(),
        "rmse": math.sqrt(mse),
        "relative_rmse": math.sqrt(mse / ref_mse) if ref_mse else None,
        "cosine": torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item(),
    }


def replay(path, tokens, library):
    import torch
    from v100_moe_convrot import ConvRot
    from v100_moe_w8a8 import W8A8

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
            raise RuntimeError("Unexpected actual long-video capture")
        x, ids, scales, reference = (data[k].to("cuda") for k in ("tokens", "ids", "scales", "reference"))
        host = [data[k].pin_memory() for k in ("fc1", "gate", "fc2")]
        del data
        if [tuple(w.shape) for w in host] != [(128, 768, 2048), (128, 768, 2048), (128, 2048, 768)]:
            raise RuntimeError("Unexpected expert weights")
        weights = [torch.empty_like(w, device="cuda") for w in host]
        moe = TorchExpertLoopFusedMoE(weights[0], weights[2], "swiglu", fc1_gate_weight=weights[1])
        dispatch, combine, activation, workers = NativeMoEDispatch(), NativeCombine(), NativeMoELUTActivation(), ConcurrentMoEExperts(2)
        dequant = Dequant(library)
        convrot = ConvRot(library)
        convrot.self_test()

        def compute():
            return moe.apply(x, ids, scales, route_dispatch=dispatch, route_combine=combine, expert_activation=activation, expert_runner=workers)

        def copy_all(device, cpu):
            for d, h in zip(device, cpu):
                d.copy_(h, non_blocking=True)

        def timed(fn):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            value = fn()
            end.record()
            end.synchronize()
            return start.elapsed_time(end), value

        reports = {}
        for name in NAMES:
            base = name.removeprefix("convrot-")
            rotated = name != base
            is_w8a8 = base == W8A8_NAME
            channel = base in (CHANNEL_NAME, W8A8_NAME)
            rotator = convrot if rotated else None
            w8a8 = None
            if is_w8a8:
                w8a8 = W8A8(library)
                w8a8.self_test()
            # Refill immutable FP16 source before quantizing each format.
            copy_all(weights, host)
            torch.cuda.synchronize()
            quant = []
            pinned = []
            if name != "fp16":
                for w in weights:
                    source = convrot.rotate(w, fp32=True) if rotated else w
                    q, s = encode_channel(source) if channel else encode(source, base)
                    del source
                    quant.append((q, s))
                    pinned.extend((q.cpu().pin_memory(), s.cpu().pin_memory()))
                device_payload = [t for pair in quant for t in pair]
                host_payload = pinned
            else:
                device_payload, host_payload = weights, host
            torch.cuda.synchronize()
            nbytes = sum(t.numel() * t.element_size() for t in device_payload)
            if nbytes != weight_payload_bytes([w.shape for w in weights], name):
                raise RuntimeError("Unexpected quantized payload size")

            def unpack(quant=quant, base=base, channel=channel):
                if base == W8A8_NAME:
                    return
                for (q, s), w in zip(quant, weights):
                    if channel:
                        convrot.unpack_channel(q, s, w)
                    else:
                        dequant(q, s, w, base)

            def resident(quant=quant, unpack=unpack, w8a8=w8a8, rotator=rotator):
                inp = rotator.rotate(x) if rotator else x
                if w8a8 is not None:

                    def int_runner(*args):
                        return w8a8.run(*args, banks=quant, rotate=rotator.rotate if rotator else None)

                    return moe.apply(inp, ids, scales, route_dispatch=dispatch, route_combine=combine, expert_activation=activation, expert_runner=int_runner)
                if quant:
                    unpack()
                if rotator is not None:

                    def rotated_runner(*args):
                        return rotator.run_fp16(*args, workers=workers.workers)

                    return moe.apply(inp, ids, scales, route_dispatch=dispatch, route_combine=combine, expert_activation=activation, expert_runner=rotated_runner)
                return compute()

            def staged(device_payload=device_payload, host_payload=host_payload, resident=resident):
                copy_all(device_payload, host_payload)
                return resident()

            if quant and not is_w8a8:
                unpack()
                torch.cuda.synchronize()
                for (q, s), w in zip(quant, weights):
                    if channel:
                        k = w.shape[-1]
                        sample = (q.view(-1, k)[:4].float() * s.view(-1)[:4, None]).half().flatten()
                        count = sample.numel()
                    else:
                        count = 64 * GROUP
                        sample = reference_unpack(q[: count if base == "int8-g64" else count // 2], s[:64], base)
                    if not torch.equal(sample, w.view(-1)[:count]):
                        raise RuntimeError(f"{name}: native unpack differs from reference")
            output = staged()
            torch.cuda.synchronize()
            metrics = error_metrics(output, reference)
            second = resident()
            torch.cuda.synchronize()
            metrics["repeat_exact"] = bool(torch.equal(output.view(torch.int16), second.view(torch.int16)))
            if name == "fp16" and not (metrics["finite"] and metrics["exact"] and metrics["repeat_exact"]):
                raise RuntimeError("Two-stream FP16 replay differs from captured production")
            del output, second
            if not metrics["finite"]:
                reports[name] = {"quality": metrics, "weight_bytes": nbytes}
                del unpack, resident, staged, quant, pinned, device_payload, host_payload
                if name != "fp16":
                    del q, s, w
                    if not is_w8a8:
                        del sample
                torch.cuda.empty_cache()
                continue
            ms = {"h2d": [], "unpack": [], "input_rotation": [], "resident": [], "staged": []}
            torch.cuda.reset_peak_memory_stats()
            for _ in range(REPEATS):
                ms["h2d"].append(timed(lambda d=device_payload, h=host_payload: copy_all(d, h))[0])
                ms["unpack"].append(timed(unpack)[0] if quant and not is_w8a8 else 0.0)
                if rotated:
                    elapsed, rotated_x = timed(lambda: convrot.rotate(x))
                    del rotated_x
                    ms["input_rotation"].append(elapsed)
                else:
                    ms["input_rotation"].append(0.0)
                elapsed, output = timed(resident)
                ms["resident"].append(elapsed)
                del output
                elapsed, output = timed(staged)
                ms["staged"].append(elapsed)
                del output
            reports[name] = {
                "quality": metrics,
                "rotation_group": 256 if rotated else 0,
                "matched_unrotated": base if rotated else None,
                "weight_bytes": nbytes,
                "compression_vs_fp16": packed_bytes(sum(w.numel() for w in weights), "fp16") / nbytes,
                "median_ms": {key: statistics.median(values) for key, values in ms.items()},
                "samples_ms": ms,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            }
            if is_w8a8:
                reports[name]["integer_gemm_backends"] = sorted(w8a8.backends)
                reports[name]["integer_gemm_calls"] = dict(w8a8.backends)
                reports[name]["activation_quant_and_rescale_included"] = True
                reports[name]["fp16_metadata_bank_bytes"] = packed_bytes(sum(w.numel() for w in weights), "fp16")
            print(f"{name}: {reports[name]}", flush=True)
            del unpack, resident, staged, quant, pinned, device_payload, host_payload
            if name != "fp16":
                del q, s, w
                if not is_w8a8:
                    del sample
            torch.cuda.empty_cache()
        return {"tokens": tokens, "results": reports}


def overview(results):
    runs = [record["replay"]["results"] for record in results.values()]
    report = {}
    for name in NAMES:
        rows = [run[name] for run in runs]
        quality = [row["quality"] for row in rows]
        entry = {
            "prompts": len(rows),
            "all_finite": all(q["finite"] for q in quality),
            "all_repeat_exact": all(q["repeat_exact"] for q in quality),
            "weight_bytes_per_block": rows[0]["weight_bytes"],
        }
        if all("median_ms" in row for row in rows):
            entry["median_ms"] = {key: statistics.median(row["median_ms"][key] for row in rows) for key in ("h2d", "unpack", "input_rotation", "resident", "staged")}
            entry["median_speedup_vs_fp16"] = {key: statistics.median(run["fp16"]["median_ms"][key] / run[name]["median_ms"][key] for run in runs) for key in ("resident", "staged", "h2d")}
            entry["max_relative_rmse"] = max((q["relative_rmse"] for q in quality if q["relative_rmse"] is not None), default=None)
            entry["min_cosine"] = min(q["cosine"] for q in quality)
        if name.removeprefix("convrot-") == W8A8_NAME:
            entry["integer_gemm_backends"] = sorted({backend for row in rows for backend in row.get("integer_gemm_backends", [])})
        if name.startswith("convrot-"):
            base = name.removeprefix("convrot-")
            entry["matched_unrotated"] = base
            pairs = [(run[base], run[name]) for run in runs]
            if all("median_ms" in plain and "median_ms" in rot for plain, rot in pairs):
                entry["median_speedup_vs_unrotated"] = {key: statistics.median(plain["median_ms"][key] / rot["median_ms"][key] for plain, rot in pairs) for key in ("resident", "staged")}
                entry["relative_rmse_change_vs_unrotated"] = [
                    rot["quality"]["relative_rmse"] - plain["quality"]["relative_rmse"] if rot["quality"]["relative_rmse"] is not None and plain["quality"]["relative_rmse"] is not None else None
                    for plain, rot in pairs
                ]
        report[name] = entry
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, help="Phase 50 capture result folder")
    p.add_argument("--replay", type=Path)
    p.add_argument("--tokens", type=int)
    p.add_argument("--library", type=Path)
    args = p.parse_args()
    if args.replay:
        if not args.tokens or not args.library:
            p.error("--tokens and --library required for replay")
        print("Phase 60 replay: " + json.dumps(replay(args.replay, args.tokens, args.library), allow_nan=False), flush=True)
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
    if not previous["complete"] or previous["commit"] != PHASE50_COMMIT or previous["frames"] != 97:
        raise RuntimeError("Expected completed Phase 50 long-video capture run")
    gpu = sweep.checked_gpu(previous["gpu"]["uuid"])
    hashes = profile.validate_libraries(previous["libraries"])
    out = bench.ROOT / "reference-results" / f"performance-phase60-long-moe-quants-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    results = {}
    summary = {"complete": False, "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"), "frames": 97, "gpu": gpu, "libraries": hashes, "results": results}
    try:
        library = out / "libv100_moe_weight_dequant.so"
        cmd = [
            str(Path(os.environ["CUDA_HOME"]) / "bin/nvcc"),
            "-O3",
            "-arch=sm_70",
            "-shared",
            "-Xcompiler",
            "-fPIC",
            str(Path(__file__).with_name("v100_moe_weight_dequant.cu")),
            str(Path(__file__).with_name("v100_moe_w8a8.cu")),
            str(Path(__file__).with_name("v100_moe_convrot.cu")),
            "-lcublas",
            "-o",
            str(library),
        ]
        with (out / "build.log").open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        summary["dequant_sha256"] = captures.sha256_file(library)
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
            rows = [line.removeprefix("Phase 60 replay: ") for line in log.read_text().splitlines() if line.startswith("Phase 60 replay: ")]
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
