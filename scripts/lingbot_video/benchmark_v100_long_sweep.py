"""Phase 44: matched three-prompt, 97-frame reconsideration of inconclusive candidates."""

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import benchmark_v100_residency as bench

FRAMES = 97
CONTROL = "phase43"
CANDIDATES = {
    CONTROL: {},
    "bulk-swiglu": {"moe_backend": "torch_expert_bulk"},
    "attention-graph": {"lingbot_v100_graph_attention": True},
    "fused-qkv": {"lingbot_v100_fused_qkv": True},
    "numa-interleave": {},
    "resident20": {"lingbot_reference_resident_blocks": 20},
    "skip-attention-metadata": {"lingbot_skip_attention_metadata": True},
    "full-qk-rope": {"lingbot_v100_native_qk_full": True},
}
LIBRARIES = {
    "native_combine": "moe_combine",
    **{
        "native_" + name: name
        for name in (
            "modulation",
            "rms_modulation",
            "rms_square",
            "qk_norm",
            "qk_rope",
            "rms_variance",
            "rms_full",
            "moe_activation",
            "moe_dispatch",
            "router_groups",
            "moe_activation_lut",
        )
    },
}
QK_FULL_HASH = "55616c2012e1056b41d4f821ea2b06835654f6c98bfa5ed88f77b03ee203ff5a"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def workloads(original):
    first = json.loads(original["prompt"])
    first["duration"] = 4
    for element in first["caption"]["prominent_elements"]:
        for action in element["actions"]:
            action["timestamp"] = "[0.0s - 4.0s]"
            action["action"] = action["action"].replace("only two relaxed steps over two seconds", "four relaxed steps over four seconds")
    extras = [
        (
            "fox",
            "A single photorealistic red fox with consistent appearance trots through a snowy pine forest at dawn. Soft snow falls around the fox.",
            "Smooth sideways tracking, keeping the fox in frame; natural real-time motion.",
            "The fox trots steadily past snow-covered tree trunks.",
        ),
        (
            "sailboat",
            "A small white sailboat with a blue sail crosses a turquoise coastal bay at golden hour. Gentle waves and a distant rocky shoreline remain consistent.",
            "Slow aerial tracking parallel to the boat, continuous shot with subtle parallax.",
            "The boat glides forward under wind power; the sail and waves move naturally.",
        ),
    ]
    prompts = [("market", first)]
    for name, scene, camera, action in extras:
        prompts.append(
            (
                name,
                {
                    "caption": {
                        "comprehensive_description": {"scene_content_description": scene, "camera_movement_description": camera},
                        "prominent_elements": [{"name": name, "description": scene, "actions": [{"timestamp": "[0.0s - 4.0s]", "action": action}]}],
                    },
                    "duration": 4,
                },
            )
        )
    return {name: dict(original, prompt=json.dumps(prompt, indent=4), num_frames=FRAMES) for name, prompt in prompts}


def schedule(names):
    others = [name for name in CANDIDATES if name != CONTROL]
    for index, prompt in enumerate(names):
        # Always establish the prompt-specific reference first. Rotate the
        # other variants to avoid identical warm/cache position each round.
        yield prompt, CONTROL
        shift = (index * 2) % len(others)
        for name in others[shift:] + others[:shift]:
            yield prompt, name


def library_hashes(previous):
    folder = bench.ROOT / "lightx2v/models/networks/lingbot_video/infer"
    hashes = {}
    for key, file in LIBRARIES.items():
        name = key + "_library_sha256"
        digest = hashlib.sha256((folder / f"libv100_{file}.so").read_bytes()).hexdigest()
        if digest != previous[name]:
            raise RuntimeError(f"Phase 43 library changed: {file}")
        hashes[name] = digest
    digest = hashlib.sha256((folder / "libv100_qk_full.so").read_bytes()).hexdigest()
    if digest != QK_FULL_HASH:
        raise RuntimeError("Phase 37 full-QK library differs from tested binary")
    hashes["native_qk_full_library_sha256"] = digest
    hashes["onecat_library_sha256"] = hashlib.sha256((bench.ROOT / "third_party/onecatrt/build/libonecat_dense.so").read_bytes()).hexdigest()
    return hashes


def checked_gpu(uuid=None):
    gpu = bench.gpu_sample()
    bench.assert_device(gpu)
    if (uuid and gpu["uuid"] != uuid) or bench.gpu_pids() or gpu["used"] > 1024 or gpu["temp"] >= 85:
        raise RuntimeError("GPU identity, temperature or idle status unsuitable for sweep")
    return gpu


def coverage(log, name):
    result = {
        "shared_activation": bench.parse_native_shared_activation(log),
        "routed_activation": bench.parse_native_moe_activation_lut(log),
        "dispatch": bench.parse_native_moe_dispatch(log),
        "router": bench.parse_native_router_groups(log),
        "full_rms": bench.parse_native_full_rms(log),
        "rms_modulation": bench.parse_native_modulation(log, rms=True),
        "variance": bench.parse_native_variance(log, full_qk=name == "full-qk-rope", full_rms=True),
        "qk_norm": bench.parse_native_qk_norm(log),
        "qk_rope": bench.parse_native_qk_rope(log, 4),
    }
    if name == "bulk-swiglu" and result["routed_activation"] != [48, 96, 144, 192]:
        raise RuntimeError("Bulk activation did not run once per block")
    if name == "full-qk-rope":
        result["full_qk"] = bench.parse_native_full_qk(log)
    if name == "skip-attention-metadata":
        result["skip_metadata"] = bench.parse_attention_metadata(log)
    for candidate, label in (("fused-qkv", "fused QKV"), ("attention-graph", "attention graph")):
        if name == candidate:
            calls = [int(n) for n in re.findall(rf"LingBot {label} cumulative calls: (\d+)", log)]
            if calls != [48, 96, 144, 192]:
                raise RuntimeError(f"Expected {label} coverage on every block")
            result[candidate] = calls
    rows = re.findall(r"LingBot compact modulation active: rows=(\d+), tokens=(\d+), width=(\d+), storage_bytes=(\d+)", log)
    components = re.findall(r"LingBot component profile: tokens=(\d+), blocks=48, attention_s=([0-9.]+), ffn_s=([0-9.]+)", log)
    if len(rows) != 4 or len(components) != 4 or any((r, w, s) != ("128", "12288", "49152") for r, _, w, s in rows):
        raise RuntimeError("Incorrect compact projection or component coverage")
    if len({int(t) for _, t, _, _ in rows} | {int(t) for t, _, _ in components}) != 1 or int(rows[0][1]) <= 20896:
        raise RuntimeError("Expected consistent longer-video token count")
    result["tokens"] = int(rows[0][1])
    result["attention_s"] = sum(float(a) for _, a, _ in components)
    result["ffn_s"] = sum(float(f) for _, _, f in components)
    return result


def run_one(out, config, request, name, gpu, control, inference_module="lightx2v.infer", expected_frames=FRAMES, timeout_s=480):
    out.mkdir(parents=True)
    raw, video = out / "candidate.raw.mp4", out / "candidate.mp4"
    request = dict(request, save_result_path=str(raw))
    write_json(out / "config.json", config)
    write_json(out / "request.json", request)
    cli = [
        sys.executable,
        "-m",
        inference_module,
        "--model_cls",
        "lingbot_video",
        "--task",
        "t2v",
        "--model_path",
        bench.MODEL,
        "--config_json",
        str(out / "config.json"),
        "--prompt",
        request["prompt"],
        "--negative_prompt",
        request["negative_prompt"],
        "--seed",
        str(request["seed"]),
        "--size",
        *map(str, request["size"]),
        "--num_frames",
        str(request["num_frames"]),
        "--save_result_path",
        str(raw),
    ]
    policy = "interleave" if name == "numa-interleave" else "default"
    cli = (
        ["numactl", "--interleave=0,1", "bash", "-c", 'numactl --show && exec "$@"', "numa-policy", *cli]
        if policy == "interleave"
        else ["bash", "-c", 'numactl --show && exec "$@"', "numa-policy", *cli]
    )
    log_file = out / "combined.log"
    log_file.write_text(shlex.join(cli) + "\n")
    result = {"configuration": name, "resident_blocks": config["lingbot_reference_resident_blocks"], "accepted": False}
    try:
        initial = checked_gpu(gpu["uuid"])
        result["host_memory_before"] = bench.host_memory_counters()
        samples = bench.supervised_run(cli, log_file, out / "telemetry.jsonl", initial, host_profile=True, timeout_s=timeout_s)
        result["host_memory_after"] = bench.host_memory_counters()
        result["host_vmstat_delta"] = {key: result["host_memory_after"]["vmstat"][key] - value for key, value in result["host_memory_before"]["vmstat"].items()}
        result.update(driver_peak_used_mib=max(s["used"] for s in samples), min_driver_free_mib=min(s["total"] - s["used"] for s in samples), max_temp_c=max(s["temp"] for s in samples))
        log = log_file.read_text()
        result["numa_policy"] = bench.parse_numa_policy(log, policy)
        if config.get("lingbot_reference_auto_residency", False):
            plans = re.findall(r"LingBot automatic residency plan: (.+)", log)
            if len(plans) != 1:
                raise RuntimeError("Expected exactly one automatic residency plan")
            plan = json.loads(plans[0])
            if plan["cap"] != config["lingbot_reference_resident_blocks"] or not 0 <= plan["count"] <= plan["cap"]:
                raise RuntimeError("Incorrect automatic resident count")
            result["residency_plan"] = plan
            result["resident_blocks"] = plan["count"]
            placements = re.findall(r"LingBot reference residency: count=\d+, indices=(\[[^\]]*\])", log)
            expected = [k * 48 // plan["count"] for k in range(plan["count"])]
            if len(placements) != 1 or json.loads(placements[0]) != expected:
                raise RuntimeError("Incorrect automatic resident placement")
            result["resident_indices"] = expected
        result.update(bench.validate_log(log, result["resident_blocks"], False, True, True, True, True, True, True))
        result["coverage"] = coverage(log, name)
        result["owned_checkpoint"] = bench.parse_owned_checkpoint(log)
        result["parallel_checkpoint"] = bench.parse_parallel_checkpoint(log)
        result.update(bench.parse_vae_cache_boundary(log))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-c", "copy", "-movflags", "+faststart", str(video)], check=True, timeout=30)
        result["decoded_sha256"] = bench.inspect_video(video, expected_frames)
        raw.unlink()
        if control is not None:
            result["matches_control"] = result["decoded_sha256"] == control["decoded_sha256"]
            if result["coverage"]["tokens"] != control["coverage"]["tokens"]:
                raise RuntimeError("Candidate changed token count")
            if name != "bulk-swiglu" and result["matches_control"] and result["coverage"]["routed_activation"] != control["coverage"]["routed_activation"]:
                raise RuntimeError("Candidate changed routed expert coverage")
        result["accepted"] = control is None or result["matches_control"]
        if not result["accepted"]:
            result["error"] = "Decoded RGB24 mismatch against matched Phase 43 control"
    except Exception as exc:
        result["error"] = str(exc)
        # A child inference failure (including OOM) may be candidate-specific.
        # Supervisor failures (temperature, identity, competing job, timeout)
        # must abort, not be interpreted as a candidate performance result.
        if (
            name == CONTROL
            or (isinstance(exc, InterruptedError))
            or (isinstance(exc, RuntimeError) and str(exc).startswith(("GPU", "Other GPU", "Eight-minute", "Inference timeout", "Expected physical GPU", "Expected 200 W")))
        ):
            raise
        checked_gpu(gpu["uuid"])
    finally:
        write_json(out / "summary.json", result)
    return result


def aggregate(results):
    overview = {}
    for name in CANDIDATES:
        runs = [v for prompt in results.values() if (v := prompt.get(name)) is not None]
        paired = [(p[CONTROL], p[name]) for p in results.values() if CONTROL in p and name in p and p[CONTROL]["accepted"] and p[name]["accepted"]]
        entry = {"attempted": len(runs), "exact_or_control": len(paired), "all_three_valid": len(paired) == 3}
        if paired:
            for label, key in (("Total Cost", "total"), ("Run DiT", "dit"), ("Run VAE Decoder", "vae")):
                base = [a["timings_s"][label][0] for a, _ in paired]
                candidate = [b["timings_s"][label][0] for _, b in paired]
                ratios = [a / b for a, b in zip(base, candidate)]
                entry[key] = {"median_seconds": statistics.median(candidate), "paired_speedups": ratios, "median_paired_speedup": statistics.median(ratios)}
            entry["max_driver_used_mib"] = max(b["driver_peak_used_mib"] for _, b in paired)
        overview[name] = entry
    return overview


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", type=Path, required=True, help="Accepted Phase 43 result directory, not a video")
    p.add_argument("--resident", type=int, choices=(16, 18), default=18, help="18 = actual Phase 43; 16 only for an explicitly labelled fallback sweep")
    args = p.parse_args()
    signal.signal(signal.SIGTERM, bench.interrupted)
    previous = json.loads((args.control / "summary.json").read_text())
    config = json.loads((args.control / "config.json").read_text())
    original = json.loads((args.control / "request.json").read_text())
    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(bench.ROOT), CUDA_HOME="/usr/local/cuda-12.9", PROFILING_DEBUG_LEVEL="2")
    os.environ.pop("LINGBOT_EXTERNAL_ATTENTION_ADAPTER", None)
    if any(key in os.environ for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("Unset OMP_NUM_THREADS and MKL_NUM_THREADS")
    if bench.command("git", "-C", str(bench.ROOT), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files have local changes")
    gpu = checked_gpu()
    hashes = library_hashes(previous)
    # Previous short run authenticates source settings and binaries only;
    # its boot ID and timing are not used as the new performance control.
    provenance = dict(previous, workload=bench.fingerprint(config, original), **hashes)
    bench.gate_phase43(previous, provenance, gpu, 4)
    if config["lingbot_reference_resident_blocks"] != 18:
        raise RuntimeError("Historical Phase 43 config must use 18 residents")
    if original["num_frames"] != 49 or original["size"] != [480, 832] or config["fps"] != 24:
        raise RuntimeError("Unexpected Phase 43 request geometry")
    if bench.inspect_video(args.control / "candidate.mp4") != bench.ANCHOR:
        raise RuntimeError("Phase 43 reference video hash mismatch")
    config["lingbot_reference_resident_blocks"] = args.resident
    prompts = workloads(original)
    out = bench.ROOT / "reference-results" / f"performance-phase44-long-r{args.resident}-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    results = {name: {} for name in prompts}
    summary = {
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "historical_control_commit": previous["commit"],
        "control_resident_blocks": args.resident,
        "gpu": gpu,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "libraries": hashes,
        "frames": FRAMES,
        "fps": 24,
        "configurations": CANDIDATES,
        "prompts": list(prompts),
        "results": results,
        "complete": False,
    }
    write_json(out / "summary.json", summary)
    write_json(out / "workloads.json", prompts)
    try:
        for index, (prompt, name) in enumerate(schedule(prompts), 1):
            print(f"[{index}/{len(prompts) * len(CANDIDATES)}] {prompt}: {name}", flush=True)
            control = results[prompt].get(CONTROL)
            one = dict(deepcopy(config), **CANDIDATES[name])
            run_dir = out / prompt / name
            try:
                result = run_one(run_dir, one, prompts[prompt], name, gpu, control)
            except BaseException:
                if (run_dir / "summary.json").is_file():
                    results[prompt][name] = json.loads((run_dir / "summary.json").read_text())
                raise
            results[prompt][name] = result
            summary["comparison"] = aggregate(results)
            write_json(out / "summary.json", summary)
            print(json.dumps({"accepted": result["accepted"], "error": result.get("error"), "timings": result.get("timings_s")}), flush=True)
        summary["complete"] = True
    finally:
        summary["comparison"] = aggregate(results)
        write_json(out / "summary.json", summary)
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
