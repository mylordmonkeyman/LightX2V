"""Phase 57: real 97-frame VAE replay with packed FP16 causal history."""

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

VARIANTS = ("control", "packed-history")
PHASE56_COMMIT = "a5a98ba94371c70c36c3475cc641caaedcdce138"
FLAG = "lingbot_vae_implicit_spatial_padding"


def pack_history(x, cache_x, history):
    """Assemble the same FP16 causal input directly in the final NDHWC storage."""
    import torch

    if history == 0:
        return x.to(dtype=torch.float16, memory_format=torch.channels_last_3d)
    used = min(history, cache_x.shape[2]) if cache_x is not None else 0
    missing = history - used
    n, c, t, h, w = x.shape
    packed = torch.empty((n, c, history + t, h, w), device=x.device, dtype=torch.float16, memory_format=torch.channels_last_3d)
    if missing:
        packed[:, :, :missing].zero_()
    if used:
        packed[:, :, missing:history].copy_(cache_x[:, :, -used:])
    packed[:, :, history:].copy_(x)
    return packed


def packed_forward(conv, x, cache_x=None):
    import torch.nn.functional as F

    pw, pw_right, ph, ph_right, history, right = conv._padding
    if pw != pw_right or ph != ph_right or history < 0 or right != 0:
        raise RuntimeError("Unsupported causal padding geometry")
    packed = pack_history(x, cache_x, history)
    # Same precision, implicit spatial padding, weights and returned FP32 as
    # the accepted Phase 56 path; only operand preparation changes.
    return F.conv3d(packed, conv.weight, conv.bias, conv.stride, (0, ph, pw), conv.dilation, conv.groups).float()


def install_variant(model, variant):
    from lightx2v.models.video_encoders.hf.lingbot_video.vae import WanCausalConv3d

    if variant == "control":
        return 0
    count = 0
    for conv in model.decoder.modules():
        if isinstance(conv, WanCausalConv3d):

            def forward(x, cache_x=None, conv=conv):
                return packed_forward(conv, x, cache_x)

            conv.forward = forward
            count += 1
    if count != 33:
        raise RuntimeError(f"Expected 33 causal Conv3d layers, got {count}")
    return count


def validate_phase56(directory, summary, captures):
    if not summary["complete"] or summary["commit"] != PHASE56_COMMIT or summary["frames"] != 97 or not summary["vae_comparison"]["all_exact_accepted"]:
        raise RuntimeError("Expected completed accepted Phase 56 A/B")
    preset = profile.read_json(bench.ROOT / "configs/lingbot_video/lingbot_video_v100_phase56.json")
    for prompt, (anchor, request_hash, tokens) in profile.ANCHORS.items():
        root = directory / prompt / "implicit-spatial-cl"
        row = summary["results"][prompt]["implicit-spatial-cl"]
        capture = captures["results"][prompt]["generation"]
        if (
            not row["accepted"]
            or row["decoded_sha256"] != anchor
            or capture["decoded_sha256"] != anchor
            or row["coverage"]["tokens"] != tokens
            or row["padding_coverage"] != [33]
            or row["stream_coverage"] != [[2, n] for n in (48, 96, 144, 192)]
            or profile.read_json(root / "config.json") != preset
            or profile.request_digest(profile.read_json(root / "request.json")) != request_hash
            or bench.inspect_video(root / "candidate.mp4", 97) != anchor
        ):
            raise RuntimeError(f"{prompt}: invalid accepted Phase 56 provenance")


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
        replay.replay(Path(source), Path(work), variant, Path(raw_control), config_overrides={FLAG: True}, installer=install_variant)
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
    validate_phase56(previous, accepted, captured)
    gpu = sweep.checked_gpu(accepted["gpu"]["uuid"])
    if captured["gpu"]["uuid"] != gpu["uuid"] or sorted(os.sched_getaffinity(0)) != accepted["cpu_affinity"]:
        raise RuntimeError("GPU identity or CPU affinity changed")
    if captured["libraries"] != accepted["libraries"]:
        raise RuntimeError("Capture library provenance differs")
    out = bench.ROOT / "reference-results" / f"performance-phase57-long-vae-history-{datetime.now():%Y%m%d-%H%M%S}"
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
        with tempfile.TemporaryDirectory(prefix=".phase57-", dir=out.parent) as scratch:
            raw_control = Path(scratch) / "control.pt"
            for prompt, (anchor, _, _) in profile.ANCHORS.items():
                rows = results[prompt] = {}
                for variant in VARIANTS:
                    work = out / prompt / variant
                    work.mkdir(parents=True)
                    print(f"Phase 57: {prompt} / {variant}", flush=True)
                    cli = [sys.executable, str(Path(__file__).resolve()), "--replay", str(source / prompt), str(work), variant, str(raw_control)]
                    samples = bench.supervised_run(cli, work / "combined.log", work / "telemetry.jsonl", sweep.checked_gpu(gpu["uuid"]))
                    result = profile.read_json(work / "result.json")
                    result["matches_phase54"] = result["decoded_sha256"] == anchor
                    result["driver_peak_used_mib"] = max(s["used"] for s in samples)
                    rows[variant] = result
                    summary["overview"] = replay.overview(results, VARIANTS)
                    sweep.write_json(out / "summary.json", summary)
                    if variant == "control" and (not result["matches_phase54"] or not all(t["matches_first"] for t in result["timings"])):
                        raise RuntimeError(f"{prompt}: fresh Phase 56 control not exact")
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
