"""Phase 54: VAE module profile and real final-latent capture at 97 frames."""

import argparse
import json
import math
import os
import re
import signal
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

import benchmark_v100_attention_counters as captures
import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_moe_parent as parent
import benchmark_v100_moe_streams_video as video
import benchmark_v100_residency as bench


def parse_profile(log):
    rows = re.findall(r"LingBot VAE module profile: (.+)", log)
    if len(rows) != 1:
        raise RuntimeError("Expected one real VAE profile")
    record = json.loads(rows[0])
    modules = record["modules"]
    if len(record["latent_shape"]) != 5 or record["latent_shape"][2] != 25:
        raise RuntimeError("Expected 25 latent frames for 97 decoded frames")
    if any(modules[name]["calls"] != count for name, count in (("model", 1), ("post_quant_conv", 1), ("decoder", 25))):
        raise RuntimeError("Incomplete 97-frame decoder coverage")
    for name, mod in modules.items():
        times = [shape["ms"] for shape in mod["shapes"]]
        if not times or not all(math.isfinite(t) and t >= 0 for t in times):
            raise RuntimeError(f"Invalid VAE timing: {name}")
        if sum(shape["calls"] for shape in mod["shapes"]) != mod["calls"] or not math.isclose(sum(times), mod["ms"], abs_tol=1e-5, rel_tol=1e-6):
            raise RuntimeError(f"Invalid VAE shape attribution: {name}")
        if mod["kind"] == "decoder_stage" and mod["calls"] != 25:
            raise RuntimeError(f"Incomplete decoder-stage coverage: {name}")
    if not any(m["kind"] == "conv3d" for m in modules.values()):
        raise RuntimeError("Missing actual decoder Conv3d operations")
    if record["outside_decoder_and_post_quant_ms"] < 0:
        raise RuntimeError("Inconsistent outer decode interval")
    return record


def overview(results):
    records = [r["profile"] for r in results.values() if "profile" in r]
    if not records:
        return {}
    keys = ("model_ms", "decoder_ms", "post_quant_ms", "outside_decoder_and_post_quant_ms")
    categories = set.intersection(*(set(r["category_inclusive_ms"]) for r in records))
    return {
        "profiles": len(records),
        "median_ms": {key: statistics.median(r[key] for r in records) for key in keys},
        "median_category_inclusive_ms": {key: statistics.median(r["category_inclusive_ms"][key] for r in records) for key in sorted(categories)},
    }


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
    parent.validate_previous(args.previous, previous, references)
    out = bench.ROOT / "reference-results" / f"performance-phase54-long-vae-profile-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    results = {}
    summary = {"complete": False, "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"), "frames": 97, "gpu": gpu, "libraries": hashes, "results": results}
    try:
        for prompt, (config, request, control) in references.items():
            work = out / prompt
            path = work / "final_latents.pt"
            config = dict(config, lingbot_v100_moe_expert_streams=2, lingbot_vae_profile_decode=True, lingbot_vae_capture_path=str(path))
            print(f"Profiling real 97-frame VAE decode: {prompt}", flush=True)
            result = sweep.run_one(work, config, request, sweep.CONTROL, gpu, control)
            results[prompt] = {"generation": result}
            if not result["accepted"] or not path.is_file():
                raise RuntimeError(f"{prompt}: production video or latent capture invalid")
            log = (work / "combined.log").read_text()
            record = results[prompt]
            record["stream_coverage"] = video.coverage(log, 2)
            record["profile"] = parse_profile(log)
            record["capture"] = {"path": str(path.relative_to(out)), "bytes": path.stat().st_size, "sha256": captures.sha256_file(path)}
            summary["overview"] = overview(results)
            sweep.write_json(out / "summary.json", summary)
        summary["complete"] = True
    except BaseException as error:
        summary["error"] = str(error)
        raise
    finally:
        summary["overview"] = overview(results)
        sweep.write_json(out / "summary.json", summary)
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
