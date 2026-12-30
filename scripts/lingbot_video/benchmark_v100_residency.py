"""Phase 13: supervised, single-run residency comparison against Phase 12."""

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ANCHOR = "1365e963baa532486b20acd6b3adabd1f8a6d45248f06c02f97472d46900221d"
ROOT = Path(__file__).resolve().parents[2]
MODEL = "/var/lib/llama/models/lingbot-video-moe-30b-a3b"
COUNTS = (12, 14, 16, 18)
MIN_FREE_MIB = 2048
CONTROL_HARD_FREE_MIB = 768
CONTROL_LOW_MEMORY_SAMPLES = 3
# Round up the observed 1.166 GiB/block. This is a planning bound, not a guarantee.
BLOCK_MIB = 1200
GPU_FIELDS = "name,uuid,memory.total,memory.used,power.limit,persistence_mode,temperature.gpu,power.draw"


def command(*args, **kwargs):
    return subprocess.check_output(args, text=True, timeout=30, **kwargs).strip()


def gpu_sample():
    fields = command("nvidia-smi", "-i", "0", "--query-gpu=" + GPU_FIELDS, "--format=csv,noheader,nounits").split(",")
    name, uuid, total, used, limit, persistence, temp, power = map(str.strip, fields)
    return dict(name=name, uuid=uuid, total=int(total), used=int(used), limit=float(limit), persistence=persistence, temp=float(temp), power=power)


def gpu_pids():
    output = command("nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits")
    return {int(line) for line in output.splitlines() if line.strip()}


def in_group(pid, group):
    try:
        return os.getpgid(pid) == group
    except ProcessLookupError:
        return False


def assert_device(sample, require_cap=True):
    if "V100" not in sample["name"] or sample["total"] < 31000:
        raise RuntimeError(f"Expected physical GPU 0 to be the 32 GB V100: {sample}")
    if require_cap and (sample["limit"] != 200 or sample["persistence"] != "Enabled"):
        raise RuntimeError(f"Expected 200 W configured limit and persistence: {sample}")


def phase12_request(log):
    request, _ = json.JSONDecoder().raw_decode(log.split("Effective request:", 1)[1].lstrip())
    if request["size"] != [480, 832] or request["num_frames"] != 49 or request["seed"] != 20261226 or request["negative_prompt"] != "":
        raise ValueError("Phase 12 effective request does not match the frozen workload")
    if not isinstance(request["prompt"], str) or not request["prompt"]:
        raise ValueError("Phase 12 prompt must be an exact nonempty string")
    return request


def candidate_config(source, count, timing_only):
    required = {
        "infer_steps": 4,
        "fps": 24,
        "sample_shift": 3,
        "sample_guide_scale": 1,
        "enable_cfg": False,
        "attn_type": "torch_sdpa",
        "lingbot_attention_layout": "auto",
        "moe_backend": "torch_expert_loop",
        "cpu_offload": True,
        "lingbot_video_reference_offload": True,
        "text_encoder_cpu_offload": True,
        "vae_cpu_offload": True,
        "vae_dtype": "FP32",
        "lingbot_reference_resident_blocks": 12,
        "lingbot_reference_async_prefetch": True,
        "lingbot_reference_threaded_prefetch": True,
        "lingbot_vae_fp16_conv3d": True,
    }
    for key, value in required.items():
        if source.get(key) != value:
            raise ValueError(f"Phase 12 config mismatch: {key} ({source.get(key)!r} != {value!r})")
    loras = source.get("lora_configs", [])
    if len(loras) != 1 or loras[0].get("strength") != 0.5 or not loras[0].get("path", "").endswith("/lightlingbot_video_moe30b_4steps_rank128_v2.safetensors"):
        raise ValueError("Unexpected LoRA")
    if source.get("lingbot_shared_cfg_staging") or source.get("lingbot_probe_attention") or source.get("lingbot_vae_capture_path"):
        raise ValueError("Unexpected diagnostic or CFG staging flag")
    return dict(source, lingbot_reference_resident_blocks=count, lingbot_profile_block_staging=not timing_only, lingbot_profile_components=not timing_only)


def fingerprint(config, request):
    compared = dict(config)
    compared.pop("lingbot_reference_resident_blocks")
    return hashlib.sha256(json.dumps([compared, request], sort_keys=True).encode()).hexdigest()


def gate_candidate(count, previous, identity, sample):
    if count == 12:
        return
    if not previous or not previous.get("accepted") or previous.get("decoded_sha256") != ANCHOR or previous.get("resident_blocks") != count - 2:
        raise RuntimeError("Provide the accepted immediately preceding count's summary.json")
    for key, value in identity.items():
        if previous.get(key) != value:
            raise RuntimeError(f"Previous run mismatch: {key}")
    if previous["gpu_uuid"] != sample["uuid"] or previous["gpu_total_mib"] != sample["total"]:
        raise RuntimeError("Previous run used another GPU")
    # Account for driver-level peak and PyTorch allocator reservation; don't add
    # them (they overlap). Sampling cannot rule out a transient higher peak.
    prior_peak = max(previous["driver_peak_used_mib"], previous.get("peak_reserved_mib") or 0)
    if prior_peak + 2 * BLOCK_MIB + MIN_FREE_MIB > sample["total"]:
        raise RuntimeError(f"Insufficient measured memory margin to try {count} residents; stop the sweep")


def inspect_video(path):
    metadata = json.loads(command("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames,avg_frame_rate,pix_fmt,codec_name", "-of", "json", str(path)))[
        "streams"
    ][0]
    expected = dict(width=832, height=480, nb_frames="49", avg_frame_rate="24/1", pix_fmt="yuv420p", codec_name="h264")
    if metadata != expected:
        raise RuntimeError(f"Unexpected video metadata: {metadata}")
    digest = command("ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "hash", "-hash", "sha256", "-")
    return digest.removeprefix("SHA256=")


def stage_times(log):
    result = {}
    for label in ("Load models", "Run Text Encoder", "infer_main", "Run DiT", "Run VAE Decoder", "RUN pipeline", "Total Cost"):
        values = re.findall(r"\b" + re.escape(label) + r" cost ([0-9.]+) seconds", log)
        if values:
            result[label] = [float(value) for value in values]
    return result


def validate_log(log, count, timing_only):
    if "eager 1CatRT (vendored kernel)" not in log or "LingBot VAE mixed precision: FP16 decoder Conv3d" not in log:
        raise RuntimeError("Expected vendored attention and mixed VAE not confirmed")
    if f"LingBot reference residency: count={count}," not in log:
        raise RuntimeError("Requested residency not confirmed")
    times = stage_times(log)
    if len(times.get("infer_main", [])) != 4 or any(len(times.get(key, [])) != 1 for key in ("Run DiT", "Run VAE Decoder", "Total Cost")):
        raise RuntimeError("Missing or unexpected stage timings")
    transfers = [int(value) for value in re.findall(r"LingBot staging profile: blocks=48, transferred=(\d+)", log)]
    peaks = [float(value) for value in re.findall(r"process_peak_reserved_GiB=([0-9.]+)", log)]
    allocated = [float(value) for value in re.findall(r"process_peak_GiB=([0-9.]+)", log)]
    if not timing_only and (transfers != [48] + [48 - count] * 3 or len(peaks) != 4 or len(allocated) != 4):
        raise RuntimeError(f"Unexpected transfer count or missing memory profiles: {transfers}")
    return dict(timings_s=times, transferred_blocks=transfers, peak_reserved_mib=max(peaks) * 1024 if peaks else None, peak_allocated_mib=max(allocated) * 1024 if allocated else None)


def stop_process(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def check_free_memory(sample, previous_low_samples, allow_control_transient_pressure):
    free = sample["total"] - sample["used"]
    if free >= MIN_FREE_MIB:
        return 0
    if not allow_control_transient_pressure:
        raise RuntimeError("Driver reports less than 2 GiB free; stop the sweep")
    if free < CONTROL_HARD_FREE_MIB:
        raise RuntimeError("Control run has less than 768 MiB free; stop the sweep")
    low_samples = previous_low_samples + 1
    if low_samples >= CONTROL_LOW_MEMORY_SAMPLES:
        raise RuntimeError("Control run has less than 2 GiB free for three consecutive samples; stop the sweep")
    return low_samples


def supervised_run(args, log_file, telemetry, initial, allow_control_transient_pressure=False):
    samples = [initial]
    start = time.monotonic()
    with log_file.open("a") as log, telemetry.open("w") as trace:

        def record(sample):
            trace.write(json.dumps(dict(sample, elapsed_s=time.monotonic() - start)) + "\n")
            trace.flush()

        record(initial)
        process = subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        low_samples = 0
        try:
            while process.poll() is None:
                if time.monotonic() - start > 480:
                    raise RuntimeError("Eight-minute inference timeout")
                sample = gpu_sample()
                record(sample)
                samples.append(sample)
                assert_device(sample)
                if sample["uuid"] != initial["uuid"]:
                    raise RuntimeError("GPU identity changed")
                if any(not in_group(pid, process.pid) for pid in gpu_pids()):
                    raise RuntimeError("Other GPU compute process detected; aborting only this benchmark")
                low_samples = check_free_memory(sample, low_samples, allow_control_transient_pressure)
                if low_samples:
                    log.write(f"Phase 13 control memory warning: free_MiB={sample['total'] - sample['used']}, consecutive_samples={low_samples}\n")
                    log.flush()
                if sample["temp"] >= 85:
                    raise RuntimeError("GPU reached conservative 85 C stop threshold")
                time.sleep(1)
            if process.returncode:
                raise RuntimeError(f"Inference exited {process.returncode}")
        finally:
            stop_process(process)
        final = gpu_sample()
        record(final)
        samples.append(final)
        assert_device(final)
        if gpu_pids():
            raise RuntimeError("GPU not idle after inference; inspect processes before continuing")
    return samples


def interrupted(signum, _frame):
    raise InterruptedError(f"Received signal {signum}")


def main():
    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resident", type=int, choices=COUNTS, required=True)
    parser.add_argument("--previous", type=Path, help="Accepted summary.json from the preceding count")
    parser.add_argument("--phase12", type=Path, default=ROOT / "reference-results/performance-phase12")
    parser.add_argument("--timing-only", action="store_true", help="Disable both block/component profiles; use matched control")
    parser.add_argument(
        "--allow-control-transient-pressure", action="store_true", help="Explicit 12-resident-only diagnostic: tolerate at most two consecutive samples below 2 GiB, never below 768 MiB"
    )
    args = parser.parse_args()
    if args.allow_control_transient_pressure and args.resident != 12:
        parser.error("--allow-control-transient-pressure is restricted to the 12-resident control")
    phase12 = args.phase12.resolve()
    original_log = (phase12 / "combined.log").read_text()
    request = phase12_request(original_log)
    config = candidate_config(json.loads((phase12 / "config.json").read_text()), args.resident, args.timing_only)

    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(ROOT), CUDA_HOME="/usr/local/cuda-12.9", PROFILING_DEBUG_LEVEL="2")
    os.environ.pop("LINGBOT_EXTERNAL_ATTENTION_ADAPTER", None)
    commit = command("git", "-C", str(ROOT), "rev-parse", "HEAD")
    changes = command("git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no")
    if changes:
        raise RuntimeError("Tracked files have local changes; preserve them and use a clean worktree")
    if not (ROOT / "third_party/onecatrt/build/libonecat_dense.so").is_file():
        raise RuntimeError("Build vendored 1CatRT first (see Phase 13 diary)")
    identity = dict(
        commit=commit,
        workload=fingerprint(config, request),
        timing_only=args.timing_only,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    )
    previous = json.loads(args.previous.read_text()) if args.previous else None
    if inspect_video(phase12 / "vendored-onecat.mp4") != ANCHOR:
        raise RuntimeError("Phase 12 video failed decoded RGB24 anchor hash")
    initial = gpu_sample()
    assert_device(initial, require_cap=False)
    if gpu_pids() or initial["used"] > 1024:
        raise RuntimeError("GPU 0 is not idle; stop competing jobs yourself before running")
    subprocess.run(["sudo", "nvidia-smi", "-i", "0", "-pm", "1"], check=True)
    subprocess.run(["sudo", "nvidia-smi", "-i", "0", "-pl", "200"], check=True)
    gpu = gpu_sample()
    assert_device(gpu)
    if gpu_pids() or gpu["used"] > 1024:
        raise RuntimeError("GPU 0 is not idle; stop competing jobs yourself before running")
    gate_candidate(args.resident, previous, identity, gpu)

    out = ROOT / "reference-results" / f"performance-phase13-r{args.resident}-{'timing' if args.timing_only else 'profile'}-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    log_file = out / "combined.log"
    summary = dict(identity, gpu_uuid=gpu["uuid"], gpu_total_mib=gpu["total"], resident_blocks=args.resident, accepted=False, phase12_timings_s=stage_times(original_log))
    summary["allow_control_transient_pressure"] = args.allow_control_transient_pressure
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    raw = out / "candidate.raw.mp4"
    video = out / "candidate.mp4"
    cli = [
        sys.executable,
        "-m",
        "lightx2v.infer",
        "--model_cls",
        "lingbot_video",
        "--task",
        "t2v",
        "--model_path",
        MODEL,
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
    print(f"Running one candidate; monitor {log_file}", flush=True)
    try:
        with log_file.open("w") as log:
            log.write(f"Commit: {commit}\nBoot ID: {Path('/proc/sys/kernel/random/boot_id').read_text()}\n")
            log.write("Original Phase 12 timings: " + json.dumps(summary["phase12_timings_s"]) + "\n")
            for cmd in (["nvidia-smi", "topo", "-m"], ["numactl", "--hardware"], ["lscpu"], [sys.executable, "-c", "import torch; print(torch.__version__, torch.version.cuda)"]):
                log.write(shlex.join(cmd) + "\n")
                try:
                    log.write(command(*cmd) + "\n")
                except (FileNotFoundError, subprocess.SubprocessError) as error:
                    log.write(f"Metadata unavailable: {error}\n")
            log.write(
                "Environment: "
                + json.dumps({k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "DTYPE", "SENSITIVE_LAYER_DTYPE", "LORA_DTYPE", "PYTHONPATH", "CUDA_HOME", "PROFILING_DEBUG_LEVEL")})
                + "\n"
            )
            log.write(shlex.join(cli) + "\n")
        before_run = gpu_sample()
        assert_device(before_run)
        if before_run["uuid"] != gpu["uuid"] or gpu_pids() or before_run["used"] > 1024:
            raise RuntimeError("GPU identity or idle status changed before inference")
        samples = supervised_run(cli, log_file, out / "telemetry.jsonl", before_run, allow_control_transient_pressure=args.allow_control_transient_pressure)
        summary.update(driver_peak_used_mib=max(s["used"] for s in samples), max_temp_c=max(s["temp"] for s in samples), samples_below_2gib=sum(s["total"] - s["used"] < MIN_FREE_MIB for s in samples))
        summary.update(validate_log(log_file.read_text(), args.resident, args.timing_only))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-c", "copy", "-movflags", "+faststart", str(video)], check=True, timeout=30)
        digest = inspect_video(video)
        summary["decoded_sha256"] = digest
        if digest != ANCHOR:
            raise RuntimeError("Decoded RGB24 mismatch; stop the sweep")
        raw.unlink()
        summary["accepted"] = True
        with log_file.open("a") as log:
            log.write(f"SHA256={digest}\n===== TEST FINISHED =====\n")
    except BaseException as error:
        summary["accepted"] = False
        summary["error"] = str(error)
        with log_file.open("a") as log:
            log.write(f"FAILED: {error}\n")
        raise
    finally:
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(json.dumps(summary, indent=2), flush=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
