"""Phase 46: capture three actual 97-frame attention calls and profile isolated SM70 replay."""

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_residency as bench

SECTIONS = ("LaunchStats", "Occupancy", "SpeedOfLight", "SchedulerStats", "WarpStateStats", "MemoryWorkloadAnalysis")
KERNEL = "regex:.*dense_flash_v100_regp_kernel.*"
WARMUP = 2
REPEATS = 5


def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def locate_ncu(explicit):
    options = [explicit] if explicit else [shutil.which("ncu"), "/usr/local/cuda-12.9/bin/ncu", "/usr/local/cuda/bin/ncu"]
    for option in options:
        if option and Path(option).is_file() and os.access(option, os.X_OK):
            return str(Path(option).resolve())
    raise RuntimeError("Nsight Compute (ncu) not found; install it or run --capture-only to preserve the real inputs")


def profile_cli(ncu, capture, tokens, destination):
    cli = [
        ncu,
        "--target-processes",
        "all",
        "--kernel-name",
        KERNEL,
        "--launch-skip",
        str(WARMUP),
        "--launch-count",
        "1",
        "--replay-mode",
        "kernel",
        "--clock-control",
        "none",
        "--cache-control",
        "none",
        "--page",
        "details",
        "--csv",
        "--export",
        str(destination),
    ]
    for section in SECTIONS:
        cli.extend(("--section", section))
    return cli + [sys.executable, str(Path(__file__).resolve()), "--replay", str(capture), "--tokens", str(tokens), "--counter-replay"]


def replay(capture, tokens, counter_replay):
    import torch

    from lightx2v.models.networks.lingbot_video.infer.onecat_adapter import attention

    with torch.inference_mode():
        if torch.cuda.get_device_capability() != (7, 0):
            raise RuntimeError("Replay requires SM70")
        data = torch.load(capture, map_location="cpu", weights_only=True)
        q, k, v = (data[key].to("cuda").unsqueeze(0) for key in ("q", "k", "v"))
        ref = data["reference"].to("cuda").reshape(1, tokens, 16, 128)
        del data
        if any(t.shape != (1, tokens, 16, 128) or t.dtype != torch.float16 for t in (q, k, v, ref)):
            raise RuntimeError("Unexpected captured attention geometry")
        for _ in range(WARMUP):
            output = attention(q, k, v)
        torch.cuda.synchronize()
        if counter_replay:
            output = attention(q, k, v)
            torch.cuda.synchronize()
            timings = []
        else:
            timings = []
            for _ in range(REPEATS):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                output = attention(q, k, v)
                end.record()
                end.synchronize()
                timings.append(start.elapsed_time(end))
        exact = bool(torch.equal(output, ref))
        finite = bool(torch.isfinite(output).all().item())
        result = {
            "exact": exact,
            "finite": finite,
            "tokens": tokens,
            "counter_replay": counter_replay,
            "adapter_times_ms": timings,
            "median_adapter_ms": statistics.median(timings) if timings else None,
        }
        print("Phase 46 replay result: " + json.dumps(result), flush=True)
        if not exact or not finite:
            raise RuntimeError("Replay output differs from the actual captured 1CatRT call")


def parse_replay(log, tokens, counters=False):
    rows = re.findall(r"Phase 46 replay result: (.+)", log)
    if len(rows) != 1:
        raise RuntimeError("Missing unique replay validation")
    result = json.loads(rows[0])
    if not result["exact"] or not result["finite"] or result["tokens"] != tokens or result["counter_replay"] != counters:
        raise RuntimeError("Replay validation failed")
    if len(result["adapter_times_ms"]) != (0 if counters else REPEATS):
        raise RuntimeError("Unexpected replay timing count")
    return result


def capture_entry(path, tokens, prompt, record):
    if not record["accepted"] or not path.is_file() or path.stat().st_size <= 4 * tokens * 16 * 128 * 2:
        raise RuntimeError(f"{prompt}: missing validated real attention capture")
    return {"path": str(path.resolve()), "tokens": tokens, "sha256": sha256_file(path), "bytes": path.stat().st_size, "control_decoded_sha256": record["decoded_sha256"]}


def reuse_entries(directory, anchors):
    manifest = profile.read_json(directory / "capture_manifest.json")
    for prompt, (expected, _, tokens) in anchors.items():
        entry = manifest[prompt]
        path = Path(entry["path"])
        if entry["tokens"] != tokens or entry["control_decoded_sha256"] != expected or path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise RuntimeError(f"Capture provenance mismatch: {prompt}")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", type=Path, help="Completed Phase 44 long sweep directory")
    p.add_argument("--capture-only", action="store_true", help="Capture and clean-replay only; useful if hardware counters require privileged access")
    p.add_argument("--reuse-captures", type=Path, help="Earlier Phase 46 result directory with capture_manifest.json")
    p.add_argument("--ncu", help="Path to the installed Nsight Compute CLI")
    p.add_argument("--replay", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--tokens", type=int, help=argparse.SUPPRESS)
    p.add_argument("--counter-replay", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.replay is not None:
        if args.tokens not in {v[2] for v in profile.ANCHORS.values()}:
            p.error("Replay requires an actual Phase 44 long token count")
        replay(args.replay, args.tokens, args.counter_replay)
        return
    if args.control is None:
        p.error("--control is required")
    signal.signal(signal.SIGTERM, bench.interrupted)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(bench.ROOT), CUDA_HOME="/usr/local/cuda-12.9", PROFILING_DEBUG_LEVEL="2")
    os.environ.pop("LINGBOT_EXTERNAL_ATTENTION_ADAPTER", None)
    if any(key in os.environ for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("Unset OMP_NUM_THREADS and MKL_NUM_THREADS")
    if bench.command("git", "-C", str(bench.ROOT), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files have local changes")
    previous = profile.read_json(args.control / "summary.json")
    gpu = sweep.checked_gpu(previous["gpu"]["uuid"])
    if sorted(os.sched_getaffinity(0)) != previous["cpu_affinity"]:
        raise RuntimeError("CPU affinity changed since Phase 44")
    hashes = profile.validate_libraries(previous["libraries"])
    references = {prompt: profile.validate_reference(args.control, previous, prompt) for prompt in profile.ANCHORS}
    ncu = None if args.capture_only else locate_ncu(args.ncu)
    out = bench.ROOT / "reference-results" / f"performance-phase46-long-r18-counters-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    inputs = out.with_name("." + out.name + "-captures")
    entries = {}
    results = {}
    summary = {
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "frames": 97,
        "gpu": gpu,
        "libraries": hashes,
        "ncu": ncu,
        "capture_only": args.capture_only,
        "results": results,
        "complete": False,
    }
    if ncu:
        summary["ncu_version"] = bench.command(ncu, "--version")
    sweep.write_json(out / "summary.json", summary)
    try:
        if args.reuse_captures:
            entries = reuse_entries(args.reuse_captures, profile.ANCHORS)
        else:
            # Four FP16 matrices per prompt, plus small serialization overhead.
            needed = sum(4 * tokens * 16 * 128 * 2 for _, _, tokens in profile.ANCHORS.values())
            if shutil.disk_usage(out.parent).free < needed + 512 * 2**20:
                raise RuntimeError("Insufficient disk space for three real attention captures")
            inputs.mkdir()
            for prompt, (config, request, control) in references.items():
                path = inputs / f"{prompt}.pt"
                print(f"Capturing actual 97-frame attention operands: {prompt}", flush=True)
                result = sweep.run_one(out / prompt / "generation", dict(config, lingbot_attention_capture_path=str(path), lingbot_capture_eager_attention=True), request, sweep.CONTROL, gpu, control)
                entries[prompt] = capture_entry(path, control["coverage"]["tokens"], prompt, result)
                results[prompt] = {"generation": result}
                sweep.write_json(out / "capture_manifest.json", entries)
        sweep.write_json(out / "capture_manifest.json", entries)
        # Clean timing and exact replay are independent of instrumented metrics.
        for prompt, entry in entries.items():
            work = out / prompt
            work.mkdir(exist_ok=True)
            record = results.setdefault(prompt, {})
            capture = Path(entry["path"])
            tokens = entry["tokens"]
            cli = [sys.executable, str(Path(__file__).resolve()), "--replay", str(capture), "--tokens", str(tokens)]
            print(f"Clean replay: {prompt}", flush=True)
            log = work / "replay.log"
            bench.supervised_run(cli, log, work / "replay-telemetry.jsonl", sweep.checked_gpu(gpu["uuid"]))
            record["replay"] = parse_replay(log.read_text(), tokens)
            sweep.write_json(out / "summary.json", summary)
        if ncu:
            for prompt, entry in entries.items():
                work = out / prompt
                record = results[prompt]
                cli = profile_cli(ncu, Path(entry["path"]), entry["tokens"], work / "kernel")
                record["ncu_command"] = cli
                print(f"Hardware counter profile: {prompt}", flush=True)
                log = work / "ncu.csv"
                try:
                    bench.supervised_run(cli, log, work / "ncu-telemetry.jsonl", sweep.checked_gpu(gpu["uuid"]))
                    record["counter_replay"] = parse_replay(log.read_text(), entry["tokens"], counters=True)
                    report = work / "kernel.ncu-rep"
                    if not report.is_file() or not report.stat().st_size:
                        raise RuntimeError("Missing hardware counter report")
                    record["counter_report"] = str(report.relative_to(out))
                finally:
                    sweep.write_json(out / "summary.json", summary)
        summary["complete"] = True
    except BaseException as error:
        summary["error"] = str(error)
        raise
    finally:
        sweep.write_json(out / "summary.json", summary)
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)
        print("Large raw captures remain outside ZIP in local capture directory (see capture_manifest.json).", flush=True)


if __name__ == "__main__":
    main()
