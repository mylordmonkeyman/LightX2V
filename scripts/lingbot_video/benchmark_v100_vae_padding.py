"""Phase 55: replay the 97-frame VAE using the actual Phase 54 latents."""

import argparse
import math
import os
import signal
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import benchmark_v100_attention_counters as captures
import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_residency as bench

VARIANTS = ("control", "explicit-cl", "implicit-spatial-cl")


def causal_forward(conv, x, cache_x, implicit_spatial):
    """Keep the original causal history; test padding/layout at the Conv3d boundary."""
    import torch
    import torch.nn.functional as F

    padding = list(conv._padding)
    if cache_x is not None and padding[4] > 0:
        x = torch.cat([cache_x.to(x.device), x], dim=2)
        padding[4] -= cache_x.shape[2]
    spatial = (0, 0, 0)
    if implicit_spatial:
        if padding[0] != padding[1] or padding[2] != padding[3]:
            raise RuntimeError("Expected symmetric spatial padding")
        spatial = (0, padding[2], padding[0])
        padding[:4] = [0] * 4
    if any(padding):
        x = F.pad(x, padding)
    x = x.contiguous(memory_format=torch.channels_last_3d)
    return F.conv3d(x, conv.weight, conv.bias, conv.stride, spatial, conv.dilation, conv.groups)


def install_variant(model, variant):
    from lightx2v.models.video_encoders.hf.lingbot_video.vae import WanCausalConv3d, _fp16_conv_forward

    if variant == "control":
        return 0
    count = 0
    for conv in model.decoder.modules():
        if isinstance(conv, WanCausalConv3d):

            def forward(x, cache_x=None, conv=conv):
                return causal_forward(conv, x, cache_x, variant == "implicit-spatial-cl")

            conv.forward = _fp16_conv_forward(forward)
            count += 1
    if not count:
        raise RuntimeError("No causal decoder convolutions patched")
    return count


def frame_difference(a, b):
    import torch

    if a.shape != b.shape or a.dtype != b.dtype:
        raise RuntimeError("Replay frame tensors do not match in shape/dtype")
    total = squared = max_error = 0.0
    changed = 0
    for x, y in zip(a, b):
        d = (x - y).abs()
        total += d.sum(dtype=torch.float64).item()
        squared += d.square().sum(dtype=torch.float64).item()
        max_error = max(max_error, d.max().item())
        changed += (x != y).sum().item()
    mse = squared / a.numel()
    return {
        "exact": changed == 0,
        "changed_fraction": changed / a.numel(),
        "mae_255": 255 * total / a.numel(),
        "max_error_255": 255 * max_error,
        "psnr_db": -10 * math.log10(mse) if mse else None,
    }


def replay(source, work, variant, raw_control):
    import torch

    from lightx2v.models.video_encoders.hf.lingbot_video.vae import LingBotVideoWanVAE
    from lightx2v.utils.video_io import save_to_video

    config = profile.read_json(source / "config.json")
    config.update(model_path=bench.MODEL, lingbot_vae_profile_decode=False)
    config.pop("lingbot_vae_capture_path", None)
    latents = torch.load(source / "final_latents.pt", map_location="cpu", weights_only=True)
    if tuple(latents.shape) != (1, 16, 25, 60, 104) or not torch.isfinite(latents).all():
        raise RuntimeError("Invalid real 97-frame capture")
    model = LingBotVideoWanVAE(config)
    patched = install_variant(model.model, variant)
    info = SimpleNamespace(task="t2v", save_result_path=None, return_result_tensor=True)
    timings = []
    first = None
    for i in range(3):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        frames = model.decode(latents, info)
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        if tuple(frames.shape) != (97, 480, 832, 3) or not torch.isfinite(frames).all():
            raise RuntimeError("Invalid replay frame tensor")
        row = {
            "seconds": seconds,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "matches_first": first is None or torch.equal(first, frames),
        }
        timings.append(row)
        print(f"{variant} replay {i + 1}: {row}", flush=True)
        if first is None:
            first = frames
        del frames
    if variant == "control":
        torch.save(first.contiguous(), raw_control)
        difference = frame_difference(first, first)
    else:
        control = torch.load(raw_control, map_location="cpu", weights_only=True)
        difference = frame_difference(control, first)
        del control
    raw, final = work / "raw.mp4", work / "video.mp4"
    save_to_video(first, str(raw), fps=24.0, method="ffmpeg")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-c", "copy", "-movflags", "+faststart", str(final)], check=True, timeout=30)
    raw.unlink()
    result = {
        "patched_conv3d": patched,
        "timings": timings,
        "cold_s": timings[0]["seconds"],
        "warm_median_s": statistics.median(t["seconds"] for t in timings[1:]),
        "frame_difference": difference,
        "decoded_sha256": bench.inspect_video(final, frames=97),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_version": torch.backends.cudnn.version(),
        "torch_version": torch.__version__,
    }
    sweep.write_json(work / "result.json", result)


def overview(results):
    output = {}
    for variant in VARIANTS[1:]:
        pairs = [(rows["control"], rows[variant]) for rows in results.values() if "control" in rows and variant in rows]
        if not pairs:
            continue
        output[variant] = {
            "prompts": len(pairs),
            "median_cold_speedup": statistics.median(a["cold_s"] / b["cold_s"] for a, b in pairs),
            "median_warm_speedup": statistics.median(a["warm_median_s"] / b["warm_median_s"] for a, b in pairs),
            "all_replay_rgb24_exact": all(a["decoded_sha256"] == b["decoded_sha256"] for a, b in pairs),
            "all_raw_exact": all(b["frame_difference"]["exact"] for _, b in pairs),
            "all_controls_match_phase54": all(a["matches_phase54"] for a, _ in pairs),
            "all_repeats_exact": all(t["matches_first"] for pair in pairs for row in pair for t in row["timings"]),
        }
    return output


def validate_source(previous, summary):
    if not summary["complete"] or summary["frames"] != 97 or set(summary["results"]) != set(profile.ANCHORS):
        raise RuntimeError("Expected complete Phase 54 profile for all three prompts")
    for prompt, row in summary["results"].items():
        capture = row["capture"]
        path = previous / prompt / "final_latents.pt"
        if not row["generation"]["accepted"] or capture["path"] != f"{prompt}/final_latents.pt":
            raise RuntimeError("Unaccepted Phase 54 capture")
        if path.stat().st_size != capture["bytes"] or captures.sha256_file(path) != capture["sha256"]:
            raise RuntimeError(f"Capture integrity mismatch: {prompt}")
        if bench.inspect_video(previous / prompt / "candidate.mp4", frames=97) != row["generation"]["decoded_sha256"]:
            raise RuntimeError(f"Source video mismatch: {prompt}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path)
    p.add_argument("--replay", nargs=4, metavar=("SOURCE", "WORK", "VARIANT", "RAW_CONTROL"))
    args = p.parse_args()
    if args.replay:
        source, work, variant, raw_control = args.replay
        if variant not in VARIANTS:
            raise ValueError("Unknown variant")
        replay(Path(source), Path(work), variant, Path(raw_control))
        return
    if not args.previous:
        p.error("--previous required")
    previous = args.previous.resolve()
    signal.signal(signal.SIGTERM, bench.interrupted)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(bench.ROOT), CUDA_HOME="/usr/local/cuda-12.9", PROFILING_DEBUG_LEVEL="2")
    if any(key in os.environ for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("Unset OMP_NUM_THREADS and MKL_NUM_THREADS")
    if bench.command("git", "-C", str(bench.ROOT), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files have local changes")
    historical = profile.read_json(previous / "summary.json")
    validate_source(previous, historical)
    gpu = sweep.checked_gpu(historical["gpu"]["uuid"])
    out = bench.ROOT / "reference-results" / f"performance-phase55-long-vae-padding-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    results = {}
    summary = {
        "complete": False,
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "frames": 97,
        "gpu": gpu,
        "source": str(previous),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "results": results,
    }
    try:
        with tempfile.TemporaryDirectory(prefix=".phase55-", dir=out.parent) as scratch:
            raw_control = Path(scratch) / "control.pt"
            for i, prompt in enumerate(profile.ANCHORS):
                rows = results[prompt] = {}
                order = VARIANTS if i % 2 == 0 else (VARIANTS[0], *reversed(VARIANTS[1:]))
                for variant in order:
                    work = out / prompt / variant
                    work.mkdir(parents=True)
                    print(f"Phase 55: {prompt} / {variant}", flush=True)
                    cli = [sys.executable, str(Path(__file__).resolve()), "--replay", str(previous / prompt), str(work), variant, str(raw_control)]
                    samples = bench.supervised_run(cli, work / "combined.log", work / "telemetry.jsonl", sweep.checked_gpu(gpu["uuid"]))
                    result = profile.read_json(work / "result.json")
                    result["matches_phase54"] = result["decoded_sha256"] == historical["results"][prompt]["generation"]["decoded_sha256"]
                    result["driver_peak_used_mib"] = max(s["used"] for s in samples)
                    rows[variant] = result
                    summary["overview"] = overview(results)
                    sweep.write_json(out / "summary.json", summary)
        summary["complete"] = True
    except BaseException as error:
        summary["error"] = str(error)
        raise
    finally:
        summary["overview"] = overview(results)
        sweep.write_json(out / "summary.json", summary)
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
