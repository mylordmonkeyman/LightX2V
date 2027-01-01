"""Phase 61B: full 97-frame compressed G32 and native fused W8A16 videos."""

import argparse
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import benchmark_v100_attention_review as review
import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_moe_postscale as postscale
import benchmark_v100_moe_streams_video as video
import benchmark_v100_residency as bench
import benchmark_v100_vae_history_video as history
import benchmark_v100_vae_padding_video as padding
from benchmark_v100_attention_counters import sha256_file
from benchmark_v100_moe_quants import PHASE50_COMMIT
from v100_moe_fused_w8a16 import build as build_fused

CONTROL = "phase58-fp16"
CONFIGURATIONS = (
    CONTROL,
    "int8-g32-r18",
    "int8-g32-r36",
    "int8-channel-fused-r18",
    "int8-channel-fused-r36",
    "convrot-int8-channel-fused-r18",
    "convrot-int8-channel-fused-r36",
)
RESIDENCY = {name: 36 if name.endswith("r36") else 18 for name in CONFIGURATIONS}
FUSED_CONFIGURATIONS = tuple(name for name in CONFIGURATIONS if "-fused-" in name)
PHASE58_COMMIT = "0a411d5cdb1e043047c62bd3b91e5074db800ebb"
PHASE60B_COMMIT = "059efea48a72b90b10fee5e3e1ec825d23923f99"
INSTALLER = "scripts.lingbot_video.phase61b_video_entry"


def validate_previous(previous):
    if not previous["complete"] or previous["commit"] != PHASE60B_COMMIT or previous["frames"] != 97:
        raise RuntimeError("Expected completed Phase 60B results")
    for prompt, (_, _, tokens) in profile.ANCHORS.items():
        replay = previous["results"][prompt]["replay"]
        if replay["tokens"] != tokens:
            raise RuntimeError("Mismatched long token count")
        for name in ("fp16", "int8-g32", "int8-g32-bounded"):
            row = replay["results"][name]
            if not row["quality"]["finite"] or not row["quality"]["repeat_exact"]:
                raise RuntimeError(f"{prompt}: invalid Phase 60B result {name}")
            if name == "fp16":
                if not row["quality"]["exact"]:
                    raise RuntimeError("Phase 60B FP16 control was not exact")
            elif row["median_ms"]["staged"] >= replay["results"]["fp16"]["median_ms"]["staged"]:
                raise RuntimeError(f"{prompt}: candidate not faster when staged")

        if replay["results"]["int8-g32-bounded"]["output_sha256"] != replay["results"]["int8-g32"]["output_sha256"]:
            raise RuntimeError("Phase 60B bounded execution changed G32 output")


def parse_preparation(log, name):
    rows = re.findall(r"Phase 61B preparation: variant=([^,]+), blocks=48, resident=(\d+), quantized=48, original_bytes=(\d+), staged_cpu_bytes=(\d+), seconds=([0-9.]+)", log)
    if name == CONTROL:
        if rows:
            raise RuntimeError("Unexpected quantization in control")
        return {"seconds": 0.0}
    if len(rows) != 1 or rows[0][0] != name:
        raise RuntimeError("Missing or wrong quantized block preparation")
    _, resident, original, compact, elapsed = rows[0]
    if int(resident) != RESIDENCY[name]:
        raise RuntimeError("Incorrect compressed residency")
    if int(compact) >= int(original):
        raise RuntimeError("No measured CPU staging compression")
    return {"seconds": float(elapsed), "original_bytes": int(original), "staged_cpu_bytes": int(compact)}


def fused_coverage(log, name, activations):
    rows = [(int(a), int(b)) for a, b in re.findall(r"Phase 61B fused coverage: gemms=(\d+), rotations=(\d+)", log)]
    if name not in FUSED_CONFIGURATIONS:
        if rows:
            raise RuntimeError("Unexpected fused GEMM in control")
        return rows
    if len(activations) != 4:
        raise RuntimeError("Missing routed activation counts")
    expected = [(3 * (b - a), 48 if name.startswith("convrot-") else 0) for a, b in zip([0] + activations, activations)]
    if rows != expected or not all(a > 0 for a, _ in rows):
        raise RuntimeError("Fused GEMMs did not cover every routed projection")
    return rows


def run_fused_replays(out, captures_dir, previous, gpu, library, summary):
    captures = profile.read_json(captures_dir / "summary.json")
    if not captures["complete"] or captures["commit"] != PHASE50_COMMIT or captures["frames"] != 97 or captures["gpu"]["uuid"] != gpu["uuid"] or captures["libraries"] != previous["libraries"]:
        raise RuntimeError("Expected the authenticated Phase 50 long-video captures")
    for prompt, (anchor, _, tokens) in profile.ANCHORS.items():
        item = captures["results"][prompt]
        generation = item["generation"]
        if not generation["accepted"] or generation["decoded_sha256"] != anchor or generation["coverage"]["tokens"] != tokens:
            raise RuntimeError(f"{prompt}: incorrect capture provenance")
        path = Path(item["capture"])
        if sha256_file(path) != item["capture_sha256"] or item["capture_sha256"] != previous["results"][prompt]["capture_sha256"]:
            raise RuntimeError(f"{prompt}: capture differs from Phase 60B")
        work = out / "fused-replay" / prompt
        work.mkdir(parents=True)
        log = work / "replay.log"
        cli = [sys.executable, str(Path(postscale.__file__).resolve()), "--replay", str(path), "--tokens", str(tokens), "--library", str(library), "--fused-replay"]
        print(f"Matched fused replay: {prompt}", flush=True)
        samples = bench.supervised_run(cli, log, work / "telemetry.jsonl", sweep.checked_gpu(gpu["uuid"]))
        rows = [line.removeprefix("Phase 60B replay: ") for line in log.read_text().splitlines() if line.startswith("Phase 60B replay: ")]
        if len(rows) != 1:
            raise RuntimeError("Missing fused replay result")
        replay = json.loads(rows[0])
        if replay["tokens"] != tokens or set(replay["results"]) != set(postscale.FUSED_CASES):
            raise RuntimeError("Incomplete fused replay")
        for name, row in replay["results"].items():
            if not row["quality"]["finite"] or not row["quality"]["repeat_exact"]:
                raise RuntimeError(f"{prompt}: nonfinite or nonrepeatable replay: {name}")
            if name in postscale.FUSED_PAIRS and (row["gemm_api_calls"].get("fused_wmma", 0) <= 0 or row["expanded_weight_workspace_bytes"] or not row["matched_kernel_quality"]["finite"]):
                raise RuntimeError(f"{prompt}: native fused execution not verified")
        summary["fused_replays"][prompt] = {"capture_sha256": item["capture_sha256"], "driver_peak_used_mib": max(s["used"] for s in samples), "replay": replay}
        sweep.write_json(out / "summary.json", summary)
    summary["fused_replay_overview"] = postscale.overview(summary["fused_replays"], fused_replay=True)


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
    video.save(out, summary, CONFIGURATIONS, CONTROL, "Phase 61B — G32 and fused W8A16 expert quantization")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--captures", type=Path, default=bench.ROOT / "reference-results/performance-phase50-long-moe-packed-20270101-032314")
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
    library = (args.previous / "libv100_moe_postscale.so").resolve()
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    if digest != previous["postscale_sha256"]:
        raise RuntimeError("Phase 60B native library changed")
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
    out = bench.ROOT / "reference-results" / f"performance-phase61b-long-moe-fused-residency-{datetime.now():%Y%m%d-%H%M%S}"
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
        "fused_replays": {},
        "source_control": str(args.control.resolve()),
        "source_replay": str(args.previous.resolve()),
    }
    try:
        fused_library = (out / "libv100_moe_fused_w8a16.so").resolve()
        build_fused(fused_library, os.environ["CUDA_HOME"], out / "fused-build.log")
        fused_digest = hashlib.sha256(fused_library.read_bytes()).hexdigest()
        summary["fused_library_sha256"] = fused_digest
        run_fused_replays(out, args.captures, previous, gpu, fused_library, summary)
        for i, (prompt, name) in enumerate(video.schedule(references, CONFIGURATIONS), 1):
            request, anchor, control_video = references[prompt]
            work = out / prompt / name
            if name != CONTROL:
                selected_library, selected_digest = (fused_library, fused_digest) if name in FUSED_CONFIGURATIONS else (library, digest)
                os.environ.update(
                    LINGBOT_PHASE61B_VARIANT=name, LINGBOT_PHASE61B_RESIDENT=str(RESIDENCY[name]), LINGBOT_PHASE61_LIBRARY=str(selected_library), LINGBOT_PHASE61_LIBRARY_SHA256=selected_digest
                )
            print(f"[{i}/{len(references) * len(CONFIGURATIONS)}] {prompt}: {name}", flush=True)
            r = sweep.run_one(work, dict(preset, lingbot_reference_resident_blocks=RESIDENCY[name]), request, name, gpu, anchor, inference_module="lightx2v.infer" if name == CONTROL else INSTALLER)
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
                    pass_coverage = [(int(a), int(b)) for a, b in re.findall(r"Phase 61B pass coverage: bound=(\d+), executed=(\d+)", log)]
                    expected = [] if name == CONTROL else [(48, 48)] + [(48 - RESIDENCY[name], 48)] * 3
                    if pass_coverage != expected:
                        raise RuntimeError("Incorrect Phase 61B per-pass compact binding/execution coverage")
                    r["quant_pass_coverage"] = pass_coverage
                    r["fused_coverage"] = fused_coverage(log, name, r["coverage"]["routed_activation"])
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
        summary["residency_exact"] = {
            prompt: (
                group["int8-g32-r18"]["decoded_sha256"] == group["int8-g32-r36"]["decoded_sha256"] if all(group[name].get("valid_measurement") for name in ("int8-g32-r18", "int8-g32-r36")) else None
            )
            for prompt, group in results.items()
        }
        summary["fused_residency_exact"] = {
            prompt: {
                prefix: (
                    group[f"{prefix}-r18"]["decoded_sha256"] == group[f"{prefix}-r36"]["decoded_sha256"] if all(group[f"{prefix}-r{count}"].get("valid_measurement") for count in (18, 36)) else None
                )
                for prefix in ("int8-channel-fused", "convrot-int8-channel-fused")
            }
            for prompt, group in results.items()
        }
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
