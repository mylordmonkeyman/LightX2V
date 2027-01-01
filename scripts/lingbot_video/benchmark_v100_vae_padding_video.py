"""Phase 56: end-to-end confirmation of Phase 55 implicit spatial padding."""

import argparse
import os
import re
import signal
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

import benchmark_v100_attention_review as review
import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_moe_streams_video as video
import benchmark_v100_residency as bench

CONTROL = "streams-2"
CANDIDATE = "implicit-spatial-cl"
CONFIGURATIONS = {CONTROL: False, CANDIDATE: True}
FLAG = "lingbot_vae_implicit_spatial_padding"
PHASE55_COMMIT = "5a02bae782b712a0b1c683ba4e4105bccaf37df4"


def padding_coverage(log, enabled):
    counts = [int(n) for n in re.findall(r"LingBot VAE implicit spatial padding: causal Conv3d count=(\d+)", log)]
    expected = [33] if enabled else []
    if counts != expected:
        raise RuntimeError(f"Incorrect VAE padding coverage: {counts}; expected {expected}")
    return counts


def validate_previous(directory, previous, references, expected_commit=PHASE55_COMMIT, candidate_name=CANDIDATE):
    if not previous["complete"] or previous["commit"] != expected_commit or previous["frames"] != 97:
        raise RuntimeError("Expected completed matching VAE replay")
    for prompt, (_, _, anchor) in references.items():
        rows = previous["results"][prompt]
        control, candidate = rows["control"], rows[candidate_name]
        for name, row in (("control", control), (candidate_name, candidate)):
            if (
                not row["matches_phase54"]
                or row["decoded_sha256"] != anchor["decoded_sha256"]
                or not row["frame_difference"]["exact"]
                or len(row["timings"]) != 3
                or not all(t["matches_first"] for t in row["timings"])
                or row["patched_conv3d"] != (33 if name == candidate_name else 0)
                or bench.inspect_video(directory / prompt / name / "video.mp4", 97) != anchor["decoded_sha256"]
            ):
                raise RuntimeError(f"{prompt}: {name} invalid replay evidence")
        if not (candidate["cold_s"] < control["cold_s"] and candidate["warm_median_s"] < control["warm_median_s"]):
            raise RuntimeError(f"{prompt}: candidate replay did not improve both timings")


def vae_comparison(results, control_name=CONTROL, candidate_name=CANDIDATE):
    pairs = [(r[control_name], r[candidate_name]) for r in results.values() if all(r.get(name, {}).get("video_completed") for name in (control_name, candidate_name))]
    if not pairs:
        return {}
    base = [a["timings_s"]["Run VAE Decoder"][0] for a, _ in pairs]
    candidate = [b["timings_s"]["Run VAE Decoder"][0] for _, b in pairs]
    ratios = [a / b for a, b in zip(base, candidate)]
    return {
        "pairs": len(pairs),
        "all_exact_accepted": len(pairs) == 3 and all(a["accepted"] and b["accepted"] for a, b in pairs),
        "control_seconds": base,
        "candidate_seconds": candidate,
        "paired_speedups": ratios,
        "median_paired_speedup": statistics.median(ratios),
        "median_seconds_saved": statistics.median(a - b for a, b in zip(base, candidate)),
    }


def save(out, summary):
    summary["vae_comparison"] = vae_comparison(summary["results"])
    video.save(out, summary, CONFIGURATIONS, CONTROL, "Phase 56 — implicit spatial VAE padding")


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
    references = {prompt: profile.validate_reference(args.control, historical, prompt) for prompt in profile.ANCHORS}
    validate_previous(args.previous, previous, references)
    preset = profile.read_json(bench.ROOT / "configs/lingbot_video/lingbot_video_v100_phase52.json")
    candidate_preset = profile.read_json(bench.ROOT / "configs/lingbot_video/lingbot_video_v100_phase56_candidate.json")
    if candidate_preset != dict(preset, **{FLAG: True}) or any(dict(config, lingbot_v100_moe_expert_streams=2) != preset for config, _, _ in references.values()):
        raise RuntimeError("Candidate config differs from accepted preset beyond tested padding flag")
    out = bench.ROOT / "reference-results" / f"performance-phase56-long-r18-vae-padding-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    results = {prompt: {} for prompt in references}
    summary = {
        "complete": False,
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "frames": 97,
        "gpu": gpu,
        "libraries": hashes,
        "cpu_affinity": affinity,
        "source_phase55": str(args.previous.resolve()),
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
                    r["padding_coverage"] = padding_coverage(log, CONFIGURATIONS[name])
                except RuntimeError as error:
                    r["accepted"] = False
                    r["error"] = str(error)
                r["decoded_metrics"] = review.decoded_metrics(args.control / prompt / sweep.CONTROL / "candidate.mp4", candidate)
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
