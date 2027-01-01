"""Phase 61: full 97-frame videos from the promising Phase 60 expert formats."""

import argparse
import hashlib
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
import benchmark_v100_vae_history_video as history
import benchmark_v100_vae_padding_video as padding

CONTROL = "phase58-fp16"
CONFIGURATIONS = (CONTROL, "int8-g64", "convrot-int8-g64", "nf4-g64")
PHASE58_COMMIT = "0a411d5cdb1e043047c62bd3b91e5074db800ebb"
PHASE60_COMMIT = "4a42ae43faef8a5a746d62f14a6631c834d333f0"
INSTALLER = "scripts.lingbot_video.phase61_video_entry"


def validate_previous(previous):
    if not previous["complete"] or previous["commit"] != PHASE60_COMMIT or previous["frames"] != 97:
        raise RuntimeError("Expected completed expanded Phase 60 results")
    for prompt, (_, _, tokens) in profile.ANCHORS.items():
        replay = previous["results"][prompt]["replay"]
        if replay["tokens"] != tokens:
            raise RuntimeError("Mismatched long token count")
        for name in ("fp16", *CONFIGURATIONS[1:]):
            row = replay["results"][name]
            if not row["quality"]["finite"] or not row["quality"]["repeat_exact"]:
                raise RuntimeError(f"{prompt}: invalid Phase 60 result {name}")
            if name == "fp16":
                if not row["quality"]["exact"]:
                    raise RuntimeError("Phase 60 FP16 control was not exact")
            elif row["median_ms"]["staged"] >= replay["results"]["fp16"]["median_ms"]["staged"]:
                raise RuntimeError(f"{prompt}: candidate not faster when staged")


def parse_preparation(log, name):
    rows = re.findall(r"Phase 61 preparation: variant=([^,]+), blocks=48, resident=18, quantized=48, original_bytes=(\d+), staged_cpu_bytes=(\d+), seconds=([0-9.]+)", log)
    if name == CONTROL:
        if rows:
            raise RuntimeError("Unexpected quantization in control")
        return {"seconds": 0.0}
    if len(rows) != 1 or rows[0][0] != name:
        raise RuntimeError("Missing or wrong quantized block preparation")
    _, original, compact, elapsed = rows[0]
    if int(compact) >= int(original):
        raise RuntimeError("No measured CPU staging compression")
    return {"seconds": float(elapsed), "original_bytes": int(original), "staged_cpu_bytes": int(compact)}


def comparison(results):
    report = {}
    for name in CONFIGURATIONS:
        pairs = [(g[CONTROL], g[name]) for g in results.values() if CONTROL in g and name in g and g[CONTROL].get("valid_measurement") and g[name].get("valid_measurement")]
        row = {"completed_pairs": len(pairs)}
        if pairs:
            row["cold_total_speedup"] = statistics.median(a["timings_s"]["Total Cost"][0] / b["timings_s"]["Total Cost"][0] for a, b in pairs)
            row["dit_speedup_excluding_encoding"] = statistics.median(a["dit_without_encoding_s"] / b["dit_without_encoding_s"] for a, b in pairs)
            row["peak_driver_mib"] = max(b["driver_peak_used_mib"] for _, b in pairs)
        report[name] = row
    return report


def save(out, summary):
    summary["quant_comparison"] = comparison(summary["results"])
    video.save(out, summary, CONFIGURATIONS, CONTROL, "Phase 61 — full-video routed expert quantization")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, bench.interrupted)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(bench.ROOT), CUDA_HOME="/usr/local/cuda-12.9", PROFILING_DEBUG_LEVEL="2")
    os.environ.pop("LINGBOT_EXTERNAL_ATTENTION_ADAPTER", None)
    if any(key in os.environ for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("Unset OMP_NUM_THREADS and MKL_NUM_THREADS")
    if bench.command("git", "-C", str(bench.ROOT), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files have local changes")
    historical = profile.read_json(args.control / "summary.json")
    previous = profile.read_json(args.previous / "summary.json")
    validate_previous(previous)
    if not historical["complete"] or historical["commit"] != PHASE58_COMMIT or historical["frames"] != 97 or not historical["vae_comparison"]["all_exact_accepted"]:
        raise RuntimeError("Expected accepted Phase 58 control")
    gpu = sweep.checked_gpu(historical["gpu"]["uuid"])
    if previous["gpu"]["uuid"] != gpu["uuid"] or sorted(os.sched_getaffinity(0)) != historical["cpu_affinity"]:
        raise RuntimeError("GPU or CPU affinity differs")
    hashes = profile.validate_libraries(historical["libraries"])
    if previous["libraries"] != hashes:
        raise RuntimeError("Native library provenance differs")
    library = (args.previous / "libv100_moe_weight_dequant.so").resolve()
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    if digest != previous["dequant_sha256"]:
        raise RuntimeError("Phase 60 native library changed")
    preset = profile.read_json(bench.ROOT / "configs/lingbot_video/lingbot_video_v100_phase58.json")
    references = {}
    for prompt, (anchor, request_hash, tokens) in profile.ANCHORS.items():
        root = args.control / prompt / "packed-history"
        row = historical["results"][prompt]["packed-history"]
        request = profile.read_json(root / "request.json")
        if (
            not row["accepted"]
            or row["decoded_sha256"] != anchor
            or row["coverage"]["tokens"] != tokens
            or profile.read_json(root / "config.json") != preset
            or profile.request_digest(request) != request_hash
            or bench.inspect_video(root / "candidate.mp4", 97) != anchor
        ):
            raise RuntimeError(f"{prompt}: invalid Phase 58 control provenance")
        references[prompt] = (request, row, root / "candidate.mp4")
    out = bench.ROOT / "reference-results" / f"performance-phase61-long-r18-moe-quants-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    results = {prompt: {} for prompt in references}
    summary = {
        "complete": False,
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "frames": 97,
        "gpu": gpu,
        "libraries": hashes,
        "quant_library_sha256": digest,
        "configurations": CONFIGURATIONS,
        "results": results,
        "source_control": str(args.control.resolve()),
        "source_replay": str(args.previous.resolve()),
    }
    try:
        for i, (prompt, name) in enumerate(video.schedule(references, CONFIGURATIONS), 1):
            request, anchor, control_video = references[prompt]
            work = out / prompt / name
            if name != CONTROL:
                os.environ.update(LINGBOT_PHASE61_VARIANT=name, LINGBOT_PHASE61_LIBRARY=str(library), LINGBOT_PHASE61_LIBRARY_SHA256=digest)
            print(f"[{i}/12] {prompt}: {name}", flush=True)
            r = sweep.run_one(work, preset, request, name, gpu, anchor, inference_module="lightx2v.infer" if name == CONTROL else INSTALLER)
            results[prompt][name] = r
            candidate = work / "candidate.mp4"
            r["video_completed"] = candidate.is_file() and "decoded_sha256" in r
            r["valid_measurement"] = False
            if r["video_completed"]:
                try:
                    log = (work / "combined.log").read_text()
                    r["stream_coverage"] = video.coverage(log, 2)
                    r["padding_coverage"] = padding.padding_coverage(log, True)
                    r["history_coverage"] = history.history_coverage(log, True)
                    r["quant_preparation"] = parse_preparation(log, name)
                    pass_coverage = [(int(a), int(b)) for a, b in re.findall(r"Phase 61 pass coverage: expanded_streamed=(\d+), rotated_dispatches=(\d+)", log)]
                    expected = [] if name == CONTROL else [(30, 48 if name.startswith("convrot-") else 0)] * 4
                    if pass_coverage != expected:
                        raise RuntimeError("Incorrect Phase 61 per-pass expansion/rotation coverage")
                    r["quant_pass_coverage"] = pass_coverage
                    r["dit_without_encoding_s"] = r["timings_s"]["Run DiT"][0] - r["quant_preparation"]["seconds"]
                    if r["dit_without_encoding_s"] <= 0:
                        raise RuntimeError("Invalid preparation timing")
                    r["staged_h2d_gib"] = [float(x) for x in re.findall(r"LingBot staging profile: blocks=48, transferred=\d+, resident_hits=\d+, H2D_GiB=([0-9.]+)", log)]
                    if len(r["staged_h2d_gib"]) != 4:
                        raise RuntimeError("Missing H2D coverage")
                    r["decoded_metrics"] = review.decoded_metrics(control_video, candidate)
                    if r.get("error") == "Decoded RGB24 mismatch against matched Phase 43 control" and name != CONTROL:
                        r.pop("error")
                    r["valid_measurement"] = not r.get("error") and r["coverage"]["tokens"] == anchor["coverage"]["tokens"]
                    r["quality_review_required"] = name != CONTROL
                except RuntimeError as error:
                    r["error"] = str(error)
                    r["valid_measurement"] = False
            sweep.write_json(work / "summary.json", r)
            save(out, summary)
            if name == CONTROL and not (r["accepted"] and r["valid_measurement"]):
                raise RuntimeError(f"{prompt}: fresh Phase 58 control failed")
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
