"""Phase 62: FP16 automatic residency at 97 and 193 frames, paired fixed controls."""

import argparse
import os
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_moe_streams_video as video
import benchmark_v100_residency as bench
import benchmark_v100_vae_history_video as history
import benchmark_v100_vae_padding_video as padding

PHASE58_COMMIT = "0a411d5cdb1e043047c62bd3b91e5074db800ebb"
CONTROL = "fixed"
CANDIDATE = "auto"
CONFIGURATIONS = (CONTROL, CANDIDATE)
LENGTHS = {97: 18, 193: 12}


def verify_plan(result, cap, fixed_count):
    sys.path.insert(0, str(bench.ROOT / "lightx2v/models/networks/lingbot_video/infer"))
    from reference_residency_budget import estimate_residency

    sys.path.pop(0)

    plan = result["residency_plan"]
    expected = estimate_residency([plan["max_block_bytes"]] * 48, cap, plan["free_bytes"], result["coverage"]["tokens"])
    if plan != expected or plan["count"] != result["resident_blocks"] or plan["required_bound_bytes"] > plan["free_bytes"]:
        raise RuntimeError("Automatic plan does not reproduce from actual token/free-memory measurements")
    if result["transferred_blocks"] != [48] + [48 - plan["count"]] * 3:
        raise RuntimeError("Incorrect transfer coverage")
    return {"selected": plan["count"], "fixed_control": fixed_count}


def save(out, summary):
    summary["comparison_by_frames"] = {
        str(frames): video.aggregate({key: group for key, group in summary["results"].items() if key.endswith(f"-{frames}")}, CONFIGURATIONS, CONTROL) for frames in LENGTHS
    }
    video.save(out, summary, CONFIGURATIONS, CONTROL, "Phase 62 — automatic FP16 residency")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", type=Path, required=True)
    args = p.parse_args()
    signal.signal(signal.SIGTERM, bench.interrupted)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(bench.ROOT), CUDA_HOME="/usr/local/cuda-12.9", PROFILING_DEBUG_LEVEL="2")
    os.environ.pop("LINGBOT_EXTERNAL_ATTENTION_ADAPTER", None)
    if any(key in os.environ for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("Unset OMP_NUM_THREADS and MKL_NUM_THREADS")
    if bench.command("git", "-C", str(bench.ROOT), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files have local changes")
    historical = profile.read_json(args.control / "summary.json")
    if not historical["complete"] or historical["commit"] != PHASE58_COMMIT or historical["frames"] != 97 or not historical["vae_comparison"]["all_exact_accepted"]:
        raise RuntimeError("Expected accepted Phase 58 control")
    gpu = sweep.checked_gpu(historical["gpu"]["uuid"])
    affinity = sorted(os.sched_getaffinity(0))
    if affinity != historical["cpu_affinity"]:
        raise RuntimeError("CPU affinity differs")
    hashes = profile.validate_libraries(historical["libraries"])
    preset = profile.read_json(bench.ROOT / "configs/lingbot_video/lingbot_video_v100_phase58.json")
    auto_preset = profile.read_json(bench.ROOT / "configs/lingbot_video/lingbot_video_v100_phase62_auto.json")
    if auto_preset != dict(preset, lingbot_reference_auto_residency=True):
        raise RuntimeError("Automatic preset differs from Phase 58 beyond the new flag")
    requests, anchors = {}, {}
    for prompt, (anchor, request_hash, tokens) in profile.ANCHORS.items():
        path = args.control / prompt / "packed-history"
        record = historical["results"][prompt]["packed-history"]
        request = profile.read_json(path / "request.json")
        if (
            not record["accepted"]
            or record["decoded_sha256"] != anchor
            or record["coverage"]["tokens"] != tokens
            or profile.read_json(path / "config.json") != preset
            or profile.request_digest(request) != request_hash
            or bench.inspect_video(path / "candidate.mp4", 97) != anchor
        ):
            raise RuntimeError(f"{prompt}: invalid historical control provenance")
        requests[prompt], anchors[prompt] = request, record

    out = bench.ROOT / "reference-results" / f"performance-phase62-auto-residency-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    results = {}
    summary = {
        "complete": False,
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "lengths": list(LENGTHS),
        "gpu": gpu,
        "libraries": hashes,
        "cpu_affinity": affinity,
        "source_control": str(args.control.resolve()),
        "configurations": CONFIGURATIONS,
        "results": results,
    }
    try:
        i = 0
        for frames, fixed_count in LENGTHS.items():
            for prompt, original in requests.items():
                key = f"{prompt}-{frames}"
                group = results[key] = {}
                request = dict(original, num_frames=frames)
                for name in CONFIGURATIONS:
                    i += 1
                    config = dict(preset, lingbot_reference_resident_blocks=fixed_count) if name == CONTROL else auto_preset
                    ref = anchors[prompt] if frames == 97 else group.get(CONTROL)
                    work = out / key / name
                    print(f"[{i}/{len(LENGTHS) * len(requests) * 2}] {key}: {name}", flush=True)
                    r = sweep.run_one(work, config, request, name, gpu, ref, expected_frames=frames)
                    group[name] = r
                    r["video_completed"] = (work / "candidate.mp4").is_file() and "decoded_sha256" in r
                    if r["video_completed"]:
                        try:
                            log = (work / "combined.log").read_text()
                            r["stream_coverage"] = video.coverage(log, 2)
                            r["padding_coverage"] = padding.padding_coverage(log, True)
                            r["history_coverage"] = history.history_coverage(log, True)
                            if name == CANDIDATE:
                                r["auto_validation"] = verify_plan(r, 18, fixed_count)
                                r["matches_fresh_fixed"] = r["decoded_sha256"] == group[CONTROL]["decoded_sha256"]
                                if not r["matches_fresh_fixed"]:
                                    raise RuntimeError("Automatic residency changed decoded video")
                        except RuntimeError as error:
                            r["accepted"] = False
                            r["error"] = str(error)
                    sweep.write_json(work / "summary.json", r)
                    save(out, summary)
                    if not r["accepted"]:
                        raise RuntimeError(f"{key}: {name} failed: {r.get('error')}")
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
