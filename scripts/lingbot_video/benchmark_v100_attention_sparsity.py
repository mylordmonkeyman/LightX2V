"""Phase 64: characterize real R0 attention at 97/193/289 frames."""

import argparse
import csv
import json
import math
import os
import signal
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_residency as bench
import benchmark_v100_residency_efficiency as efficiency

sys.path.insert(0, str(bench.ROOT / "lightx2v/models/networks/lingbot_video/infer"))
from attention_sparsity import BLOCKS, FRACTIONS, TARGETS, query_samples

sys.path.pop(0)

PHASE63_COMMIT = "66ddf4914ef0772ee3b56fe90bd80d3877f05af3"
LENGTHS = (97, 193, 289)
METHODS = {f"oracle-{x}" for x in TARGETS} | {f"pooled-{x}" for x in FRACTIONS} | {f"temporal-{x}" for x in (1, 4, 8)}


def read_samples(path, tokens):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = 4 * len(BLOCKS) * 16 * 4
    if len(rows) != expected:
        raise RuntimeError(f"Expected {expected} head/tile observations, got {len(rows)}")
    grid = rows[0]["grid"]
    n_video = math.prod(grid)
    samples = query_samples(n_video, tokens)
    wanted = {(step, block, head, region, start, tuple(indices)) for step in range(4) for block in BLOCKS for head in range(16) for region, start, indices in samples}
    seen = set()
    for row in rows:
        key = (row["step"], row["block"], row["head"], row["region"], row["query_tile_start"], tuple(row["query_indices"]))
        if key in seen or row["tokens"] != tokens or row["grid"] != grid or row["n_video"] != n_video or set(row["selections"]) != METHODS:
            raise RuntimeError("Unexpected sparsity coverage")
        seen.add(key)
        if not math.isfinite(row["dense_reference_relative_l2"]) or row["dense_reference_relative_l2"] < 0:
            raise RuntimeError("Non-finite sampled dense comparison")
        for selection in row["selections"].values():
            for field in ("tile_fraction", "key_fraction", "mean_mass", "min_mass"):
                if not 0 <= selection[field] <= 1.0001:
                    raise RuntimeError("Invalid sparsity metric")
            error = selection["relative_l2"]
            if error is not None and (not math.isfinite(error) or error < 0):
                raise RuntimeError("Invalid approximation error")
    if seen != wanted:
        raise RuntimeError("Missing requested step/layer/head/tile")
    return rows


def stats(values):
    valid = sorted(x for x in values if x is not None)
    if not valid:
        return {"count": 0, "missing": len(values)}
    return {
        "count": len(valid),
        "missing": len(values) - len(valid),
        "min": valid[0],
        "median": statistics.median(valid),
        "p05": valid[math.floor(0.05 * (len(valid) - 1))],
        "p95": valid[math.ceil(0.95 * (len(valid) - 1))],
        "max": valid[-1],
    }


def aggregate(rows):
    if not rows:
        return {}
    result = {"observations": len(rows), "dense_reference_relative_l2": stats([r["dense_reference_relative_l2"] for r in rows])}
    result["locality"] = {field: stats([r["locality"][field] for r in rows]) for field in rows[0]["locality"]}
    result["selections"] = {method: {field: stats([r["selections"][method][field] for r in rows]) for field in rows[0]["selections"][method]} for method in sorted(METHODS)}
    return result


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        region = row["region"]
        grouped[region].append(row)
        grouped[f"{region}-head{row['head']}"].append(row)
        grouped[f"{region}-step{row['step']}-block{row['block']}"].append(row)
    return {key: aggregate(group) for key, group in grouped.items()}


def save(out, summary, samples_by_length):
    summary["by_frames"] = {str(frames): summarize(rows) for frames, rows in samples_by_length.items()}
    sweep.write_json(out / "summary.json", summary)
    # Compact table for comparing the measured candidate masks. Tile fractions
    # describe arithmetic opportunities, not kernel speedups.
    with (out / "policy-summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "frames",
                "query_region",
                "method",
                "observations",
                "median_tile_fraction",
                "p95_tile_fraction",
                "median_mass",
                "p05_min_mass",
                "median_relative_l2",
                "p95_relative_l2",
                "undefined_errors",
            ]
        )
        for frames, regions in summary["by_frames"].items():
            for region in ("video", "text"):
                if region not in regions:
                    continue
                for method, measures in regions[region]["selections"].items():
                    error = measures["relative_l2"]
                    writer.writerow(
                        [
                            frames,
                            region,
                            method,
                            regions[region]["observations"],
                            measures["tile_fraction"]["median"],
                            measures["tile_fraction"]["p95"],
                            measures["mean_mass"]["median"],
                            measures["min_mass"]["p05"],
                            error.get("median"),
                            error.get("p95"),
                            error["missing"],
                        ]
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", required=True, type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, bench.interrupted)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(bench.ROOT), CUDA_HOME="/usr/local/cuda-12.9", PROFILING_DEBUG_LEVEL="2")
    os.environ.pop("LINGBOT_EXTERNAL_ATTENTION_ADAPTER", None)
    if any(key in os.environ for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("Unset OMP_NUM_THREADS and MKL_NUM_THREADS")
    if bench.command("git", "-C", str(bench.ROOT), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files have local changes")
    previous = profile.read_json(args.previous / "summary.json")
    if not previous["complete"] or previous["commit"] != PHASE63_COMMIT:
        raise RuntimeError("Expected complete Phase 63 reference")
    gpu = sweep.checked_gpu(previous["gpu"]["uuid"])
    affinity = sorted(os.sched_getaffinity(0))
    if affinity != previous["cpu_affinity"]:
        raise RuntimeError("CPU affinity differs")
    hashes = profile.validate_libraries(previous["libraries"])
    preset = profile.read_json(bench.ROOT / "configs/lingbot_video/lingbot_video_v100_phase62_auto.json")
    preset["lingbot_reference_resident_blocks"] = 0
    references = {}
    for prompt, (digest, request_hash, tokens) in profile.ANCHORS.items():
        request = profile.read_json(args.previous / f"{prompt}-97" / "cap-r0" / "request.json")
        if profile.request_digest(request) != request_hash:
            raise RuntimeError(f"{prompt}: original request changed")
        for frames in LENGTHS:
            key = f"{prompt}-{frames}"
            ref = previous["results"][key]["cap-r0"]
            req = dict(request, num_frames=frames)
            efficiency.validate_source(args.previous, key, "cap-r0", preset, req, frames, ref)
            if ref["resident_blocks"] != 0 or (frames == 97 and (ref["decoded_sha256"] != digest or ref["coverage"]["tokens"] != tokens)):
                raise RuntimeError(f"{key}: invalid Phase 63 reference")
            references[key] = (req, ref)
    out = bench.ROOT / "reference-results" / f"performance-phase64-attention-sparsity-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    summary = {
        "complete": False,
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "source_phase63": str(args.previous.resolve()),
        "gpu": gpu,
        "cpu_affinity": affinity,
        "libraries": hashes,
        "timings_instrumented_not_performance": True,
        "results": {},
    }
    grouped = defaultdict(list)
    try:
        for i, (key, (req, ref)) in enumerate(references.items(), 1):
            frames = req["num_frames"]
            work = out / key / "probe"
            path = work / "attention-samples.jsonl"
            config = dict(preset, lingbot_attention_sparsity_path=str(path))
            print(f"[{i}/{len(references)}] {key}: sampled dense attention", flush=True)
            row = sweep.run_one(work, config, req, "probe", gpu, ref, expected_frames=frames, timeout_s=1800)
            summary["results"][key] = row
            if not row["accepted"]:
                raise RuntimeError(f"{key}: exact dense reference failed: {row.get('error')}")
            efficiency.validate_auto(work, row, 0)
            samples = read_samples(path, ref["coverage"]["tokens"])
            row["observations"] = len(samples)
            row["video_completed"] = (work / "candidate.mp4").is_file()
            row["sparsity"] = summarize(samples)
            grouped[frames].extend(samples)
            sweep.write_json(work / "summary.json", row)
            save(out, summary, grouped)
        summary["complete"] = True
    except BaseException as error:
        summary["error"] = str(error)
        raise
    finally:
        save(out, summary, grouped)
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
