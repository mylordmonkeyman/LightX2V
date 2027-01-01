"""Phase 45: detailed production-path profiling of three exact 97-frame controls."""

import argparse
import hashlib
import json
import math
import os
import re
import signal
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

import benchmark_v100_long_sweep as sweep
import benchmark_v100_residency as bench

PHASE44_COMMIT = "75011b7394868c321597ffd304b766bd6ffd24ec"
CONFIG_HASH = "0542c7622e2e92aec7fa8fb63af759f889cf9c59bc448364afa942b84b950937"
# Phase 44 archive: validated per-prompt decoded RGB24, input fingerprint,
# and actual full token count, not an assumed common geometry.
ANCHORS = {
    "market": (
        "3f719dafe1417ae99f41b4ef2b47b2b7a5f885416a24d61c734d5113833163c4",
        "de7d2671859aad515fbff3467c7f93fbc80c3b67adcc51f6003ff12a7b8aedab",
        39615,
    ),
    "fox": (
        "56afce39f1f71ff0090c986f0051195ae79d61cc58a1c7f9e19ffde90bac83f6",
        "fd19c143a2087d62b7e1183175da60b176c23a811610b8273d37595123470cf1",
        39182,
    ),
    "sailboat": (
        "a5e04a59fe9fe01154f4e1da86e4cc5b403847c3facc4ca48ccf8ad76e8fe5cc",
        "8bdb66c6a7c958fc6e42386679935c98fd5180c910f225cd1aeeb3ca250da463",
        39190,
    ),
}
ATTENTION_STAGES = (
    "q_projection",
    "k_projection",
    "v_projection",
    "qk_norm_rope",
    "attention_metadata",
    "attention_qkv_layout",
    "attention_kernel",
    "attention_backend_return",
    "attention_out",
)
OTHER_STAGES = (
    "pre_attention_modulation",
    "between_attention_ffn",
    "router",
    "expert_dispatch",
    "expert_compute",
    "expert_combine",
    "shared_projections",
    "shared_activation",
    "shared_down",
    "post_ffn_residual",
)
PROFILE_FLAGS = {
    "lingbot_profile_breakdown": True,
    "lingbot_profile_expert_breakdown": True,
    "lingbot_profile_attention_breakdown": True,
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def request_digest(request):
    return digest({key: value for key, value in request.items() if key != "save_result_path"})


def read_json(path):
    return json.loads(path.read_text())


def validate_reference(directory, summary, prompt):
    expected_hash, expected_request, tokens = ANCHORS[prompt]
    source = directory / prompt / sweep.CONTROL
    record = read_json(source / "summary.json")
    config = read_json(source / "config.json")
    request = read_json(source / "request.json")
    if (
        not summary["complete"]
        or summary["commit"] != PHASE44_COMMIT
        or summary["control_resident_blocks"] != 18
        or summary["frames"] != sweep.FRAMES
        or summary["fps"] != 24
        or record != summary["results"][prompt][sweep.CONTROL]
        or not record["accepted"]
        or record["decoded_sha256"] != expected_hash
        or record["coverage"]["tokens"] != tokens
        or digest(config) != CONFIG_HASH
        or request_digest(request) != expected_request
        or request_digest(read_json(directory / "workloads.json")[prompt]) != expected_request
        or request["num_frames"] != sweep.FRAMES
        or request["size"] != [480, 832]
    ):
        raise RuntimeError(f"Phase 44 {prompt} reference provenance mismatch")
    if bench.inspect_video(source / "candidate.mp4", sweep.FRAMES) != expected_hash:
        raise RuntimeError(f"Phase 44 {prompt} reference video mismatch")
    return config, request, record


def validate_libraries(previous):
    folder = bench.ROOT / "lightx2v/models/networks/lingbot_video/infer"
    files = {key + "_library_sha256": folder / f"libv100_{file}.so" for key, file in sweep.LIBRARIES.items()}
    files["onecat_library_sha256"] = bench.ROOT / "third_party/onecatrt/build/libonecat_dense.so"
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
    for key, value in hashes.items():
        if value != previous[key]:
            raise RuntimeError(f"Accepted Phase 44 library identity mismatch: {key}")
    return hashes


def parse_profile(log, tokens):
    steps = [json.loads(line) for line in re.findall(r"LingBot breakdown profile: (.+)", log)]
    if len(steps) != 4:
        raise RuntimeError("Expected four detailed 97-frame profiles")
    names = ATTENTION_STAGES + OTHER_STAGES
    samples = {name: [] for name in names}
    for step in steps:
        if step["blocks"] != 48 or step["tokens"] != tokens or set(step["stages"]) != set(names):
            raise RuntimeError("Unexpected attention profile coverage or token count")
        for name, stage in step["stages"].items():
            times = stage["per_block_ms"]
            if stage["calls"] != 48 or len(times) != 48 or any(not math.isfinite(v) or v < 0 for v in times):
                raise RuntimeError(f"Invalid or incomplete per-block intervals: {name}")
            if not math.isclose(sum(times) / 1000, stage["seconds"], rel_tol=1e-8, abs_tol=1e-8):
                raise RuntimeError(f"Inconsistent per-block sum: {name}")
            samples[name].extend(times)
    totals = {}
    for name, values in samples.items():
        totals[name] = {
            "calls": len(values),
            "seconds": sum(values) / 1000,
            "median_ms": statistics.median(values),
            "min_ms": min(values),
            "max_ms": max(values),
        }
    attention_s = sum(totals[name]["seconds"] for name in ATTENTION_STAGES)
    kernel_s = totals["attention_kernel"]["seconds"]
    if attention_s <= 0 or kernel_s <= 0:
        raise RuntimeError("Missing positive attention timings")
    # Two dense matrix products, standard multiply-add = two FLOPs.
    # This is an effective logical rate, not a hardware-counter measurement.
    logical_flops = 192 * 4 * tokens * tokens * 16 * 128
    return {
        "steps": steps,
        "totals": totals,
        "attention_s": attention_s,
        "kernel_share_of_attention": kernel_s / attention_s,
        "dense_logical_flops": logical_flops,
        "kernel_effective_tflops": logical_flops / kernel_s / 1e12,
        "qkv_layout_minimum_bytes": 192 * 3 * tokens * 16 * 128 * 2 * 2,
    }


def overview(results):
    valid = [result for result in results.values() if result.get("accepted") and "profile" in result]
    if not valid:
        return {"valid_profiles": 0}
    return {
        "valid_profiles": len(valid),
        "median_stage_seconds": {name: statistics.median(r["profile"]["totals"][name]["seconds"] for r in valid) for name in ATTENTION_STAGES + OTHER_STAGES},
        "median_attention_s": statistics.median(r["profile"]["attention_s"] for r in valid),
        "median_kernel_share": statistics.median(r["profile"]["kernel_share_of_attention"] for r in valid),
        "median_kernel_effective_tflops": statistics.median(r["profile"]["kernel_effective_tflops"] for r in valid),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True, help="Completed Phase 44 long-video sweep directory")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, bench.interrupted)
    previous = read_json(args.control / "summary.json")
    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(bench.ROOT), CUDA_HOME="/usr/local/cuda-12.9", PROFILING_DEBUG_LEVEL="2")
    os.environ.pop("LINGBOT_EXTERNAL_ATTENTION_ADAPTER", None)
    if any(key in os.environ for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("Unset OMP_NUM_THREADS and MKL_NUM_THREADS")
    if bench.command("git", "-C", str(bench.ROOT), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files have local changes")
    gpu = sweep.checked_gpu(previous["gpu"]["uuid"])
    if sorted(os.sched_getaffinity(0)) != previous["cpu_affinity"]:
        raise RuntimeError("CPU affinity changed since Phase 44")
    hashes = validate_libraries(previous["libraries"])
    references = {prompt: validate_reference(args.control, previous, prompt) for prompt in ANCHORS}
    out = bench.ROOT / "reference-results" / f"performance-phase45-long-r18-profile-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    results = {}
    summary = {
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "phase44_commit": previous["commit"],
        "profile_only": True,
        "frames": sweep.FRAMES,
        "fps": 24,
        "gpu": gpu,
        "libraries": hashes,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "profile_flags": PROFILE_FLAGS,
        "results": results,
        "complete": False,
    }
    sweep.write_json(out / "summary.json", summary)
    try:
        for index, (prompt, (config, request, control)) in enumerate(references.items(), 1):
            print(f"[{index}/3] 97-frame profile: {prompt}", flush=True)
            run_dir = out / prompt
            try:
                result = sweep.run_one(run_dir, dict(config, **PROFILE_FLAGS), request, sweep.CONTROL, gpu, control)
                results[prompt] = result
                if not result["accepted"]:
                    raise RuntimeError(f"{prompt}: decoded hash mismatch")
                result["profile"] = parse_profile((run_dir / "combined.log").read_text(), control["coverage"]["tokens"])
                result["profile_minus_historical_total_s"] = result["timings_s"]["Total Cost"][0] - control["timings_s"]["Total Cost"][0]
                result["historical_control_timings_s"] = control["timings_s"]
                sweep.write_json(run_dir / "summary.json", result)
                print(json.dumps({"prompt": prompt, "exact": True, "stages": result["profile"]["totals"]}), flush=True)
            except BaseException as error:
                if (run_dir / "summary.json").is_file():
                    result = results.setdefault(prompt, read_json(run_dir / "summary.json"))
                    result["accepted"] = False
                    result["error"] = str(error)
                    sweep.write_json(run_dir / "summary.json", result)
                raise
            finally:
                summary["profile_overview"] = overview(results)
                sweep.write_json(out / "summary.json", summary)
        summary["complete"] = True
    finally:
        summary["profile_overview"] = overview(results)
        sweep.write_json(out / "summary.json", summary)
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
