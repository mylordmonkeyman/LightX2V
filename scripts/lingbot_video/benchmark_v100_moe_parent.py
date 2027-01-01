"""Phase 53: reuse the caller as one of two concurrent expert streams."""

import argparse
import os
import re
import signal
import subprocess
from datetime import datetime
from pathlib import Path

import benchmark_v100_attention_review as review
import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_moe_streams_video as video
import benchmark_v100_residency as bench

CONTROL = "streams-2"
CONFIGURATIONS = {CONTROL: False, "parent-worker": True}
PHASE52_COMMIT = "8f99bc3f6be80edf5dee7ca61ebfadebe169003c"


def parent_coverage(log, enabled):
    rows = [int(n) for n in re.findall(r"LingBot concurrent experts parent stream cumulative calls: (\d+)", log)]
    expected = [48, 96, 144, 192] if enabled else []
    if rows != expected:
        raise RuntimeError(f"Incorrect parent-worker coverage: {rows}, expected {expected}")
    return rows


def validate_previous(directory, previous, references):
    if not previous["complete"] or previous["commit"] != PHASE52_COMMIT or previous["frames"] != 97:
        raise RuntimeError("Expected completed Phase 52 full-video run")
    preset = profile.read_json(bench.ROOT / "configs/lingbot_video/lingbot_video_v100_phase52.json")
    for prompt, (config, request, control) in references.items():
        source = directory / prompt / CONTROL
        record = profile.read_json(source / "summary.json")
        expected = dict(config, lingbot_v100_moe_expert_streams=2)
        if (
            record != previous["results"][prompt][CONTROL]
            or not record["accepted"]
            or not record["video_completed"]
            or record["decoded_sha256"] != control["decoded_sha256"]
            or record["coverage"]["tokens"] != control["coverage"]["tokens"]
            or record["stream_coverage"] != [[2, n] for n in (48, 96, 144, 192)]
            or profile.read_json(source / "config.json") != expected
            or preset != expected
            or profile.request_digest(profile.read_json(source / "request.json")) != profile.request_digest(request)
        ):
            raise RuntimeError(f"{prompt}: Phase 52 provenance mismatch")
        if bench.inspect_video(source / "candidate.mp4", sweep.FRAMES) != control["decoded_sha256"]:
            raise RuntimeError(f"{prompt}: Phase 52 video mismatch")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    args = p.parse_args()
    signal.signal(signal.SIGTERM, bench.interrupted)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(bench.ROOT), CUDA_HOME="/usr/local/cuda-12.9", PROFILING_DEBUG_LEVEL="2")
    os.environ.pop("LINGBOT_EXTERNAL_ATTENTION_ADAPTER", None)
    if any(key in os.environ for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("Unset OMP_NUM_THREADS and MKL_NUM_THREADS")
    if bench.command("git", "-C", str(bench.ROOT), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files have local changes")
    historical = profile.read_json(args.control / "summary.json")
    previous = profile.read_json(args.previous / "summary.json")
    gpu = sweep.checked_gpu(historical["gpu"]["uuid"])
    if previous["gpu"]["uuid"] != gpu["uuid"] or sorted(os.sched_getaffinity(0)) != historical["cpu_affinity"]:
        raise RuntimeError("GPU identity or CPU affinity changed")
    hashes = profile.validate_libraries(historical["libraries"])
    if hashes != previous["libraries"]:
        raise RuntimeError("Phase 52 native library identity changed")
    references = {prompt: profile.validate_reference(args.control, historical, prompt) for prompt in profile.ANCHORS}
    validate_previous(args.previous, previous, references)
    out = bench.ROOT / "reference-results" / f"performance-phase53-long-r18-moe-parent-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    results = {prompt: {} for prompt in references}
    summary = {
        "complete": False,
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "frames": 97,
        "gpu": gpu,
        "libraries": hashes,
        "configurations": CONFIGURATIONS,
        "source_phase52": str(args.previous.resolve()),
        "source_control": str(args.control.resolve()),
        "results": results,
    }
    try:
        for i, (prompt, name) in enumerate(video.schedule(references, CONFIGURATIONS), 1):
            config, request, control = references[prompt]
            config = dict(config, lingbot_v100_moe_expert_streams=2)
            if name == "parent-worker":
                config["lingbot_v100_moe_parent_stream"] = True
            work = out / prompt / name
            print(f"[{i}/6] {prompt}: {name}", flush=True)
            r = sweep.run_one(work, config, request, name, gpu, control)
            results[prompt][name] = r
            candidate = work / "candidate.mp4"
            r["video_completed"] = candidate.is_file() and "decoded_sha256" in r
            if r["video_completed"]:
                try:
                    log = (work / "combined.log").read_text()
                    r["stream_coverage"] = video.coverage(log, 2)
                    r["parent_coverage"] = parent_coverage(log, name == "parent-worker")
                except RuntimeError as error:
                    r["accepted"] = False
                    r["error"] = str(error)
                r["decoded_metrics"] = review.decoded_metrics(args.control / prompt / sweep.CONTROL / "candidate.mp4", candidate)
            sweep.write_json(work / "summary.json", r)
            video.save(out, summary, CONFIGURATIONS, CONTROL, "Phase 53 — parent-worker comparison")
            if name == CONTROL and not r["accepted"]:
                raise RuntimeError(f"{prompt}: fresh production control failed")
        summary["complete"] = True
    except BaseException as error:
        summary["error"] = str(error)
        raise
    finally:
        video.save(out, summary, CONFIGURATIONS, CONTROL, "Phase 53 — parent-worker comparison")
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
