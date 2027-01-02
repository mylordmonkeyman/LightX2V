"""Phase 65: calibrate and independently validate selective attention policies."""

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
from attention_selective_probe import BLOCKS, FRACTIONS, TILE, video_samples

sys.path.pop(0)

PHASE63_COMMIT = "66ddf4914ef0772ee3b56fe90bd80d3877f05af3"
LENGTHS = (97, 193, 289)
METHODS = tuple(f"pooled-{x}" for x in FRACTIONS)
CRITERIA = ("relative_l2", "worst_row_relative_l2")
THRESHOLDS = (0.005, 0.01, 0.025, 0.05)


def group_key(row):
    return f"{row['step']}:{row['block']}:{row['head']}"


def read_samples(path, tokens, variant):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = 4 * len(BLOCKS) * 16 * 3
    if len(rows) != expected:
        raise RuntimeError(f"Expected {expected} observations, got {len(rows)}")
    grid = rows[0]["grid"]
    n_video = math.prod(grid)
    if not 0 < n_video <= tokens:
        raise RuntimeError("Invalid video grid")
    wanted = {(s, b, h, start, tuple(ids)) for s in range(4) for b in BLOCKS for h in range(16) for start, ids in video_samples(n_video, variant)}
    seen = set()
    for row in rows:
        key = (row["step"], row["block"], row["head"], row["query_tile_start"], tuple(row["query_indices"]))
        if key in seen or row["tokens"] != tokens or row["grid"] != grid or row["n_video"] != n_video or row["variant"] != variant or set(row["selections"]) != set(METHODS):
            raise RuntimeError("Unexpected selective attention coverage")
        seen.add(key)
        dense_error = row["dense_reference_relative_l2"]
        if not math.isfinite(dense_error) or dense_error < 0:
            raise RuntimeError("Invalid dense reference comparison")
        for selection in row["selections"].values():
            for field in ("tile_fraction", "key_fraction", "mean_mass", "min_mass"):
                if not 0 <= selection[field] <= 1.0001:
                    raise RuntimeError("Invalid sparsity metric")
            for field in CRITERIA:
                error = selection[field]
                if error is not None and (not math.isfinite(error) or error < 0):
                    raise RuntimeError("Invalid approximation error")
    if seen != wanted:
        raise RuntimeError("Missing step/block/head/query tile")
    return rows


def build_policies(runs):
    groups = defaultdict(list)
    for rows in runs.values():
        for row in rows:
            groups[group_key(row)].append(row)
    if not groups or any(len(rows) != 3 * len(runs) for rows in groups.values()):
        raise RuntimeError("Incomplete calibration group")
    policies = {}
    for criterion in CRITERIA:
        for threshold in THRESHOLDS:
            chosen = {}
            for key, rows in groups.items():
                for method in METHODS:
                    errors = [row["selections"][method][criterion] for row in rows]
                    if all(e is not None and e <= threshold for e in errors):
                        chosen[key] = {"method": method, "calibration_max_error": max(errors)}
                        break
            policies[f"{criterion}-{threshold}"] = {"criterion": criterion, "threshold": threshold, "eligible_groups": len(chosen), "total_groups": len(groups), "selected": chosen}
    return policies


def evaluate(policy, runs):
    report = {}
    all_failed = set()
    for name, rows in runs.items():
        errors, failed = [], set()
        invalid = violations = selected = 0
        skipped = []
        for row in rows:
            key = group_key(row)
            choice = policy["selected"].get(key)
            if choice is None:
                skipped.append(0.0)
                continue
            selected += 1
            selection = row["selections"][choice["method"]]
            error = selection[policy["criterion"]]
            skipped.append((1 - min(1.0, selection["key_fraction"])) * (row["n_video"] // TILE * TILE / row["tokens"]))
            if error is None or error > policy["threshold"]:
                violations += 1
                failed.add(key)
            if error is None:
                invalid += 1
            else:
                errors.append(error)
        all_failed.update(failed)
        report[name] = {
            "observations": len(rows),
            "selected_observations": selected,
            "violating_observations": violations,
            "invalid_observations": invalid,
            "violating_groups": len(failed),
            "max_selected_error": max(errors, default=None),
            "estimated_attention_matmul_fraction_skipped": statistics.mean(skipped),
        }
    return {"runs": report, "violating_groups_union": len(all_failed)}


def heldout_requests(template):
    scenes = (
        (
            "potter",
            61051,
            "A close-up of a potter shaping wet clay on a spinning wheel; fine droplets, moving fingers and expressive facial details.",
            "Slow lateral dolly, keeping the hands and face in focus.",
            "Potter",
            "An artist in a linen apron",
            "Shapes a vase with both hands and glances upward.",
        ),
        (
            "cyclist",
            61052,
            "A cyclist in a busy city rides past patterned storefronts, moving pedestrians and reflective windows.",
            "Smooth tracking camera alongside the bicycle.",
            "Cyclist",
            "A cyclist in a bright jacket",
            "Pedals through the changing street scene.",
        ),
        (
            "aquarium",
            61053,
            "An underwater aquarium scene with many crossing fish, rippling caustics and finely textured coral.",
            "Slow forward tracking through the water.",
            "Fish",
            "A group of small colorful fish",
            "Swim in intersecting paths around the coral.",
        ),
    )
    result = {}
    for name, seed, scene, camera, element, description, action in scenes:
        caption = {
            "caption": {
                "comprehensive_description": {"scene_content_description": scene, "camera_movement_description": camera},
                "prominent_elements": [{"name": element, "description": description, "actions": [{"timestamp": "[0.0s - 12.0s]", "action": action}]}],
            },
            "duration": 12,
        }
        result[f"{name}-289"] = dict(template, prompt=json.dumps(caption), seed=seed, num_frames=289)
    return result


def save(out, summary, policies, calibration, validation):
    summary["policy_evaluations"] = {
        key: {
            "criterion": policy["criterion"],
            "threshold": policy["threshold"],
            "eligible_groups": policy["eligible_groups"],
            "total_groups": policy["total_groups"],
            "calibration": evaluate(policy, calibration),
            "validation": evaluate(policy, validation),
        }
        for key, policy in policies.items()
    }
    sweep.write_json(out / "summary.json", summary)
    with (out / "policy-evaluation.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "policy",
                "split",
                "request",
                "eligible_groups",
                "total_groups",
                "selected_observations",
                "violating_observations",
                "invalid_observations",
                "violating_groups",
                "max_selected_error",
                "estimated_attention_matmul_fraction_skipped",
            ]
        )
        for key, entry in summary["policy_evaluations"].items():
            for split in ("calibration", "validation"):
                for name, row in entry[split]["runs"].items():
                    writer.writerow(
                        [
                            key,
                            split,
                            name,
                            entry["eligible_groups"],
                            entry["total_groups"],
                            *[
                                row[field]
                                for field in (
                                    "selected_observations",
                                    "violating_observations",
                                    "invalid_observations",
                                    "violating_groups",
                                    "max_selected_error",
                                    "estimated_attention_matmul_fraction_skipped",
                                )
                            ],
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
    out = bench.ROOT / "reference-results" / f"performance-phase65-attention-selective-{datetime.now():%Y%m%d-%H%M%S}"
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
    calibration, validation, policies = {}, {}, {}
    heldout = heldout_requests(next(iter(references.values()))[0])

    def run(key, mode, request, control):
        work = out / key / mode
        path = work / "attention-samples.jsonl"
        config = dict(preset)
        if mode != "clean":
            config.update(lingbot_attention_sparsity_path=str(path), lingbot_attention_sparsity_variant=mode)
        row = sweep.run_one(work, config, request, mode, gpu, control, expected_frames=request["num_frames"], timeout_s=2700)
        summary["results"].setdefault(key, {})[mode] = row
        if not row["accepted"]:
            raise RuntimeError(f"{key}/{mode}: dense generation failed: {row.get('error')}")
        efficiency.validate_auto(work, row, 0)
        if mode != "clean":
            samples = read_samples(path, row["coverage"]["tokens"], mode)
            row["observations"] = len(samples)
            row["max_dense_reference_relative_l2"] = max(s["dense_reference_relative_l2"] for s in samples)
            (calibration if mode == "calibration" else validation)[key] = samples
        sweep.write_json(work / "summary.json", row)
        sweep.write_json(out / "summary.json", summary)
        return row

    try:
        total = len(references) + 2 * len(heldout)
        i = 0
        for key, (req, ref) in references.items():
            i += 1
            print(f"[{i}/{total}] {key}: calibration (dense)", flush=True)
            run(key, "calibration", req, ref)
        policies = build_policies(calibration)
        if any(p["total_groups"] != 4 * len(BLOCKS) * 16 for p in policies.values()):
            raise RuntimeError("Incomplete policy group coverage")
        # Freeze before running a single validation request.
        sweep.write_json(out / "frozen-policies.json", policies)
        save(out, summary, policies, calibration, validation)
        for key, req in heldout.items():
            i += 1
            print(f"[{i}/{total}] {key}: clean held-out control", flush=True)
            clean = run(key, "clean", req, None)
            i += 1
            print(f"[{i}/{total}] {key}: validation (dense)", flush=True)
            run(key, "validation", req, clean)
            save(out, summary, policies, calibration, validation)
        summary["complete"] = True
    except BaseException as error:
        summary["error"] = str(error)
        raise
    finally:
        save(out, summary, policies, calibration, validation)
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
