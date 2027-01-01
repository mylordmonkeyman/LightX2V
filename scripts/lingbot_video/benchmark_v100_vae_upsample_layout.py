"""Phase 59: real long-video FP32 spatial upsample layout replay."""

import argparse
import os
import signal
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_residency as bench
import benchmark_v100_vae_padding as replay

VARIANTS = ("control", "upsample-nhwc")
PHASE58_COMMIT = "0a411d5cdb1e043047c62bd3b91e5074db800ebb"
CONTROL_FLAGS = {"lingbot_vae_implicit_spatial_padding": True, "lingbot_vae_packed_history": True}


def upsample_nhwc(original):
    import torch

    def forward(x):
        return original(x.contiguous(memory_format=torch.channels_last))

    return forward


def install_variant(model, variant):
    import torch
    from torch import nn

    if variant == "control":
        return 0
    count = 0
    # Target only the three spatial upsample+3x3 FP32 convolutions,
    # not the attention QKV/projection Conv2d layers.
    for block in model.decoder.up_blocks:
        if block.upsamplers is None:
            continue
        resample = block.upsamplers[0].resample
        upsample, conv = resample
        if not isinstance(conv, nn.Conv2d) or conv.weight.dtype != torch.float32 or conv.kernel_size != (3, 3):
            raise RuntimeError("Unexpected spatial upsampling convolution")
        nn.utils.convert_conv2d_weight_memory_format(conv, torch.channels_last)
        upsample.forward = upsample_nhwc(upsample.forward)
        count += 1
    if count != 3:
        raise RuntimeError(f"Expected 3 FP32 upsampling Conv2d modules, got {count}")
    return count


def validate_phase58(directory, summary, captures):
    if not summary["complete"] or summary["commit"] != PHASE58_COMMIT or summary["frames"] != 97 or not summary["vae_comparison"]["all_exact_accepted"]:
        raise RuntimeError("Expected completed accepted Phase 58 A/B")
    preset = profile.read_json(bench.ROOT / "configs/lingbot_video/lingbot_video_v100_phase58.json")
    for prompt, (anchor, request_hash, tokens) in profile.ANCHORS.items():
        root = directory / prompt / "packed-history"
        row = summary["results"][prompt]["packed-history"]
        if (
            not row["accepted"]
            or row["decoded_sha256"] != anchor
            or captures["results"][prompt]["generation"]["decoded_sha256"] != anchor
            or profile.read_json(root / "summary.json") != row
            or row["coverage"]["tokens"] != tokens
            or row["padding_coverage"] != [33]
            or row["history_coverage"] != [33]
            or row["stream_coverage"] != [[2, n] for n in (48, 96, 144, 192)]
            or profile.read_json(root / "config.json") != preset
            or profile.request_digest(profile.read_json(root / "request.json")) != request_hash
            or bench.inspect_video(root / "candidate.mp4", 97) != anchor
        ):
            raise RuntimeError(f"{prompt}: invalid accepted Phase 58 provenance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--replay", nargs=4, metavar=("SOURCE", "WORK", "VARIANT", "RAW_CONTROL"))
    args = parser.parse_args()
    if args.replay:
        source, work, variant, raw_control = args.replay
        if variant not in VARIANTS:
            raise ValueError("Unknown replay variant")
        replay.replay(Path(source), Path(work), variant, Path(raw_control), config_overrides=CONTROL_FLAGS, installer=install_variant, count_key="patched_upsample_conv2d")
        return
    if not args.captures or not args.previous:
        parser.error("--captures and --previous required")
    source, previous = args.captures.resolve(), args.previous.resolve()
    signal.signal(signal.SIGTERM, bench.interrupted)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(bench.ROOT), CUDA_HOME="/usr/local/cuda-12.9", PROFILING_DEBUG_LEVEL="2")
    if any(key in os.environ for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("Unset OMP_NUM_THREADS and MKL_NUM_THREADS")
    if bench.command("git", "-C", str(bench.ROOT), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files have local changes")
    captured = profile.read_json(source / "summary.json")
    accepted = profile.read_json(previous / "summary.json")
    replay.validate_source(source, captured)
    validate_phase58(previous, accepted, captured)
    gpu = sweep.checked_gpu(accepted["gpu"]["uuid"])
    if captured["gpu"]["uuid"] != gpu["uuid"] or sorted(os.sched_getaffinity(0)) != accepted["cpu_affinity"]:
        raise RuntimeError("GPU identity or CPU affinity changed")
    if captured["libraries"] != accepted["libraries"]:
        raise RuntimeError("Capture library provenance differs")
    out = bench.ROOT / "reference-results" / f"performance-phase59-long-vae-upsample-layout-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    results = {}
    summary = {
        "complete": False,
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "frames": 97,
        "gpu": gpu,
        "source": str(source),
        "control": str(previous),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "results": results,
    }
    try:
        with tempfile.TemporaryDirectory(prefix=".phase59-", dir=out.parent) as scratch:
            raw_control = Path(scratch) / "control.pt"
            for prompt, (anchor, _, _) in profile.ANCHORS.items():
                rows = results[prompt] = {}
                for variant in VARIANTS:
                    work = out / prompt / variant
                    work.mkdir(parents=True)
                    print(f"Phase 59: {prompt} / {variant}", flush=True)
                    cli = [sys.executable, str(Path(__file__).resolve()), "--replay", str(source / prompt), str(work), variant, str(raw_control)]
                    samples = bench.supervised_run(cli, work / "combined.log", work / "telemetry.jsonl", sweep.checked_gpu(gpu["uuid"]))
                    result = profile.read_json(work / "result.json")
                    result["matches_phase54"] = result["decoded_sha256"] == anchor
                    result["driver_peak_used_mib"] = max(s["used"] for s in samples)
                    rows[variant] = result
                    summary["overview"] = replay.overview(results, VARIANTS)
                    sweep.write_json(out / "summary.json", summary)
                    if variant == "control" and (not result["matches_phase54"] or not all(t["matches_first"] for t in result["timings"])):
                        raise RuntimeError(f"{prompt}: fresh Phase 58 control not exact")
        summary["complete"] = True
    except BaseException as error:
        summary["error"] = str(error)
        raise
    finally:
        summary["overview"] = replay.overview(results, VARIANTS)
        sweep.write_json(out / "summary.json", summary)
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
