"""Phase 58: end-to-end confirmation of Phase 57 packed causal history."""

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
import benchmark_v100_vae_history as history
import benchmark_v100_vae_padding_video as padding

CONTROL = "implicit-spatial-cl"
CANDIDATE = "packed-history"
CONFIGURATIONS = {CONTROL: False, CANDIDATE: True}
FLAG = "lingbot_vae_packed_history"
PHASE57_COMMIT = "ce74b8110854d169ac71c00d01b8854fece1305d"


def history_coverage(log, enabled):
    counts = [int(n) for n in re.findall(r"LingBot VAE packed history: causal Conv3d count=(\d+)", log)]
    expected = [33] if enabled else []
    if counts != expected:
        raise RuntimeError(f"Incorrect packed history coverage: {counts}; expected {expected}")
    return counts


def save(out, summary):
    summary["vae_comparison"] = padding.vae_comparison(summary["results"], CONTROL, CANDIDATE)
    video.save(out, summary, CONFIGURATIONS, CONTROL, "Phase 58 — packed causal VAE history")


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
    affinity = sorted(os.sched_getaffinity(0))
    if previous["gpu"]["uuid"] != gpu["uuid"] or affinity != historical["cpu_affinity"] or affinity != previous["cpu_affinity"]:
        raise RuntimeError("GPU identity or CPU affinity changed")
    hashes = profile.validate_libraries(historical["libraries"])
    history.validate_phase56(args.control, historical)
    references = {}
    for prompt in profile.ANCHORS:
        root = args.control / prompt / CONTROL
        references[prompt] = (profile.read_json(root / "config.json"), profile.read_json(root / "request.json"), historical["results"][prompt][CONTROL])
    padding.validate_previous(args.previous, previous, references, PHASE57_COMMIT, CANDIDATE)
    preset = profile.read_json(bench.ROOT / "configs/lingbot_video/lingbot_video_v100_phase56.json")
    candidate_preset = profile.read_json(bench.ROOT / "configs/lingbot_video/lingbot_video_v100_phase58_candidate.json")
    if candidate_preset != dict(preset, **{FLAG: True}):
        raise RuntimeError("Candidate config differs from accepted preset beyond tested history flag")
    out = bench.ROOT / "reference-results" / f"performance-phase58-long-r18-vae-history-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    results = {prompt: {} for prompt in references}
    summary = {
        "complete": False,
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "frames": 97,
        "gpu": gpu,
        "libraries": hashes,
        "cpu_affinity": affinity,
        "source_phase57": str(args.previous.resolve()),
        "source_control": str(args.control.resolve()),
        "configurations": CONFIGURATIONS,
        "results": results,
    }
    try:
        for i, (prompt, name) in enumerate(video.schedule(references, CONFIGURATIONS), 1):
            _, request, anchor = references[prompt]
            config = candidate_preset if CONFIGURATIONS[name] else preset
            work = out / prompt / name
            print(f"[{i}/6] {prompt}: {name}", flush=True)
            r = sweep.run_one(work, config, request, name, gpu, anchor)
            results[prompt][name] = r
            candidate = work / "candidate.mp4"
            r["video_completed"] = candidate.is_file() and "decoded_sha256" in r
            if r["video_completed"]:
                try:
                    log = (work / "combined.log").read_text()
                    r["stream_coverage"] = video.coverage(log, 2)
                    r["padding_coverage"] = padding.padding_coverage(log, True)
                    r["history_coverage"] = history_coverage(log, CONFIGURATIONS[name])
                except RuntimeError as error:
                    r["accepted"] = False
                    r["error"] = str(error)
                r["decoded_metrics"] = review.decoded_metrics(args.control / prompt / CONTROL / "candidate.mp4", candidate)
            sweep.write_json(work / "summary.json", r)
            save(out, summary)
            if name == CONTROL and not r["accepted"]:
                raise RuntimeError(f"{prompt}: fresh production control failed")
        summary["complete"] = True
    except BaseException as error:
        summary["error"] = str(error)
        raise
    finally:
        save(out, summary)
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
