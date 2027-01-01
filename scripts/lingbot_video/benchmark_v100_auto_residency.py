"""Phase 62: FP16 automatic residency at 97 and 193 frames, paired fixed controls.

Revised scheduler initialization/cache trimming is tested on every auto run.
--resume reuses verified fixed controls only. Failed memory/solver-handle
attempts get at most two fresh-process retries at a lower cap; their logs
are archived separately and their time is not included in successful timings.
"""

import argparse
import json
import os
import re
import shutil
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

PHASE62_ORIGINAL_COMMIT = "3a8651f7082bbf2f729c798594bb5ae5d4cfcb97"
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


def retry_cap(log, cap):
    """Retry only explicit memory/solver-handle failures after a valid plan."""
    if not re.search(r"torch\.(?:cuda\.)?OutOfMemoryError:|CUDA out of memory|CUSOLVER_STATUS_(?:INTERNAL_ERROR|ALLOC_FAILED).*cusolverDnCreate", log):
        return None
    plans = re.findall(r"LingBot automatic residency plan: (.+)", log)
    if len(plans) != 1:
        return None
    plan = json.loads(plans[0])
    if plan["cap"] != cap or not 0 < plan["count"] <= cap:
        return None
    return max(0, plan["count"] - 2)


def run_auto(work, config, request, gpu, ref, frames):
    retries = []
    for attempt in range(1, 4):
        result = sweep.run_one(work, config, request, CANDIDATE, gpu, ref, expected_frames=frames)
        cap = config["lingbot_reference_resident_blocks"]
        lower = None
        if not result["accepted"] and result.get("error") == "Inference exited 1" and attempt < 3:
            lower = retry_cap((work / "combined.log").read_text(), cap)
        if lower is None:
            result["attempted_cap"] = cap
            result["retries"] = retries
            return result
        failed = work.with_name(f"auto-attempt{attempt}-failed")
        work.rename(failed)
        retries.append({"directory": failed.name, "cap": cap, "next_cap": lower, "error": result["error"]})
        print(f"  Memory/solver failure; retry same request in a fresh process with cap R{lower}", flush=True)
        config = dict(config, lingbot_reference_resident_blocks=lower)


def reuse_fixed(source, work, previous, key, config, request, frames):
    record = previous["results"].get(key, {}).get(CONTROL)
    if not record or not record["accepted"] or not record.get("video_completed"):
        return None
    old = source / key / CONTROL
    if (
        profile.read_json(old / "summary.json") != record
        or profile.read_json(old / "config.json") != config
        or profile.request_digest(profile.read_json(old / "request.json")) != profile.request_digest(request)
        or bench.inspect_video(old / "candidate.mp4", frames) != record["decoded_sha256"]
    ):
        raise RuntimeError(f"{key}: previous fixed control failed provenance validation")
    shutil.copytree(old, work)
    return dict(record, reused_from=str(old.resolve()))


def save(out, summary):
    summary["comparison_by_frames"] = {
        str(frames): video.aggregate({key: group for key, group in summary["results"].items() if key.endswith(f"-{frames}")}, CONFIGURATIONS, CONTROL) for frames in LENGTHS
    }
    video.save(out, summary, CONFIGURATIONS, CONTROL, "Phase 62 — automatic FP16 residency")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--resume", type=Path, help="Reuse authenticated, completed fixed runs from the original Phase 62 sweep")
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
    previous = None
    if args.resume:
        previous = profile.read_json(args.resume / "summary.json")
        if (
            previous["commit"] != PHASE62_ORIGINAL_COMMIT
            or previous["source_control"] != summary["source_control"]
            or previous["gpu"]["uuid"] != gpu["uuid"]
            or previous["libraries"] != hashes
            or previous["cpu_affinity"] != affinity
            or previous["lengths"] != list(LENGTHS)
            or previous["configurations"] != list(CONFIGURATIONS)
        ):
            raise RuntimeError("Resume source is not the matching original Phase 62 sweep")
        summary["resume_source"] = str(args.resume.resolve())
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
                    if name == CONTROL:
                        r = reuse_fixed(args.resume, work, previous, key, config, request, frames) if previous else None
                        if r is None:
                            r = sweep.run_one(work, config, request, name, gpu, ref, expected_frames=frames)
                        else:
                            print("  Reused verified fixed control", flush=True)
                    else:
                        r = run_auto(work, config, request, gpu, ref, frames)
                    group[name] = r
                    r["video_completed"] = (work / "candidate.mp4").is_file() and "decoded_sha256" in r
                    if r["video_completed"]:
                        try:
                            log = (work / "combined.log").read_text()
                            r["stream_coverage"] = video.coverage(log, 2)
                            r["padding_coverage"] = padding.padding_coverage(log, True)
                            r["history_coverage"] = history.history_coverage(log, True)
                            if name == CANDIDATE:
                                if log.count("LingBot automatic residency scheduler solver warmed") != 1 or log.count("LingBot automatic residency scheduler cache trim:") != 4:
                                    raise RuntimeError("Missing scheduler memory-management coverage")
                                r["auto_validation"] = verify_plan(r, r["attempted_cap"], fixed_count)
                                r["matches_fixed_control"] = r["decoded_sha256"] == group[CONTROL]["decoded_sha256"]
                                if not r["matches_fixed_control"]:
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
