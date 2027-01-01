"""Phase 13: supervised, single-run residency comparison against Phase 12."""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ANCHOR = "1365e963baa532486b20acd6b3adabd1f8a6d45248f06c02f97472d46900221d"
ROOT = Path(__file__).resolve().parents[2]
MODEL = "/var/lib/llama/models/lingbot-video-moe-30b-a3b"
COUNTS = (12, 14, 16, 18, 20)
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


def candidate_config(source, count, timing_only, packed=False):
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
    config = dict(source, lingbot_reference_resident_blocks=count, lingbot_profile_block_staging=not timing_only, lingbot_profile_components=not timing_only)
    if packed:
        config["lingbot_reference_packed_staging"] = True
    return config


def fingerprint(config, request):
    compared = dict(config)
    compared.pop("lingbot_reference_resident_blocks")
    return hashlib.sha256(json.dumps([compared, request], sort_keys=True).encode()).hexdigest()


def same_inference_revision(previous, current):
    if previous == current:
        return True
    # Permit continuing a sweep after launcher/test/diary-only changes.
    # No model, kernel, configuration, platform or dependency changes.
    if not all(isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{40}", sha) for sha in (previous, current)):
        return False
    allowed = {
        "scripts/lingbot_video/benchmark_v100_residency.py",
        "scripts/lingbot_video/test_benchmark_v100_residency.py",
        "docs/lingbot_v100_performance.md",
    }
    git = ("git", "-C", str(ROOT))
    try:
        if command(*git, "merge-base", previous, current) != previous:
            return False
        changed = set(command(*git, "diff", "--no-renames", "--name-only", previous, current, "--").splitlines())
    except (OSError, subprocess.SubprocessError):
        return False
    return changed <= allowed


def gate_candidate(count, previous, identity, sample):
    if count == 12:
        return
    if not previous or previous.get("diagnostic_timing_not_comparable") or not previous.get("accepted") or previous.get("decoded_sha256") != ANCHOR or previous.get("resident_blocks") != count - 2:
        raise RuntimeError("Provide the accepted immediately preceding count's summary.json")
    for key, value in identity.items():
        if key == "commit":
            if not same_inference_revision(previous.get(key), value):
                raise RuntimeError("Previous run inference revision differs")
        elif previous.get(key) != value:
            raise RuntimeError(f"Previous run mismatch: {key}")
    if previous["gpu_uuid"] != sample["uuid"] or previous["gpu_total_mib"] != sample["total"]:
        raise RuntimeError("Previous run used another GPU")
    assert_projected_capacity(count, previous, sample)


def assert_projected_capacity(count, previous, sample):
    # Account for driver-level peak and PyTorch allocator reservation; don't add
    # them (they overlap). Sampling cannot rule out a transient higher peak.
    prior_peak = max(previous["driver_peak_used_mib"], previous.get("peak_reserved_mib") or 0)
    if prior_peak + 2 * BLOCK_MIB > sample["total"]:
        raise RuntimeError(f"Projected memory exceeds device capacity; cannot try {count} residents; stop the sweep")


def gate_native_combine(previous, control_identity, sample):
    # This is a same-count operator A/B, not an increasing-residency sweep.
    if (
        not previous
        or not previous.get("accepted")
        or previous.get("diagnostic_timing_not_comparable")
        or previous.get("decoded_sha256") != ANCHOR
        or previous.get("resident_blocks") != 16
        or previous.get("commit") != "a266550ba97271fed7109a94832254e00632b118"
    ):
        raise RuntimeError("Provide the accepted Phase 14 packed 16-resident control summary")
    for key in ("workload", "timing_only", "cpu_affinity", "boot_id"):
        if previous.get(key) != control_identity[key]:
            raise RuntimeError(f"Control run mismatch: {key}")
    if previous["gpu_uuid"] != sample["uuid"] or previous["gpu_total_mib"] != sample["total"]:
        raise RuntimeError("Control run used another GPU")


def gate_vae_cache_trim(previous, control_identity, sample):
    if (
        not previous
        or not previous.get("accepted")
        or previous.get("diagnostic_timing_not_comparable")
        or previous.get("decoded_sha256") != ANCHOR
        or previous.get("resident_blocks") != 18
        or previous.get("commit") != "fc8055a3d8b9e3f1d3b9cdf0dec6b56fd434cf37"
    ):
        raise RuntimeError("Provide the accepted Phase 15E packed 18-resident native-combine control")
    for key in ("workload", "timing_only", "cpu_affinity", "boot_id", "native_combine_library_sha256"):
        if previous.get(key) != control_identity[key]:
            raise RuntimeError(f"Control run mismatch: {key}")
    if previous["gpu_uuid"] != sample["uuid"] or previous["gpu_total_mib"] != sample["total"]:
        raise RuntimeError("Control run used another GPU")


def gate_double_host(previous, control_identity, sample, control_phase="15f"):
    expected_commit = {
        "15f": "4a4b9fc26f7b477b2933921f5c91cd98eda989b0",
        "16a": "b834a17c35d906c3b2dd7251f78d08e57fd1ee5c",
        "17a": "89fea0a73d4985795965720050e60c3b16baabbd",
        "18": "c772ddd659fac3009b0b8da5ea048535d7f365cb",
        "19b": "0d3fe9e50a45833bb31b4332503463624a8763a1",
        "21": "500be06c0fafa3990c6aa28d847cf898be964958",
        "23": "136d90a277ef317dcfcdf751c868d3820667a73e",
        "27": "11f2707605bc86e011c73d8639e76e987c922a6e",
        "30": "f8430ac5df4d906e01eaeade16e7e9844f28631f",
        "31": "bc9e741d4b5b12f4f47a545d029de3d66752a080",
        "32": "ef3e41e09226bf9d89c0f81b419a7d621f972d15",
        "34": "a389dd169f6350b21c5fd40db7d4835e0472cfb4",
        "35": "048323c272344154ae3bb99101013ea5ee4b245f",
        "36": "4d9aec303a71c2e2a442c6ad7bde484863a45c4e",
        "38": "814c5bf72b1dd34b45eca2464f4c0703bf70e1f4",
        "39": "4169e63fcf05149f67f0ea778fbf8efdcfbdbb0e",
        "40": "d5acaeac249437775a008b8b3a7d628fd7d6c15b",
        "41": "6b23929a2b24e59596b6bc890808194e726b774d",
        "42": "e153d74c2fc6c5f6eb6ba29692d72d407bab14a1",
        "43": "8b8912ecd808eee68d43b501eb72a5f4607fbee2",
    }[control_phase]
    if (
        not previous
        or not previous.get("accepted")
        or previous.get("diagnostic_timing_not_comparable")
        or previous.get("decoded_sha256") != ANCHOR
        or previous.get("resident_blocks") != 18
        or previous.get("commit") != expected_commit
    ):
        raise RuntimeError(f"Provide accepted Phase {control_phase.upper()} 18-resident control")
    for key in ("workload", "timing_only", "cpu_affinity", "boot_id", "native_combine_library_sha256"):
        if previous.get(key) != control_identity[key]:
            raise RuntimeError(f"Control run mismatch: {key}")
    if previous["gpu_uuid"] != sample["uuid"] or previous["gpu_total_mib"] != sample["total"]:
        raise RuntimeError("Control run used another GPU")


def parse_numa_policy(log, expected):
    policies = re.findall(r"^policy:\s*(\w+)\s*$", log, re.MULTILINE)
    if policies != [expected]:
        raise RuntimeError(f"Expected observed NUMA policy {expected}; found {policies}")
    if expected == "interleave":
        masks = re.findall(r"^interleavemask:[ \t]*(.+)$", log, re.MULTILINE)
        if len(masks) != 1 or masks[0].split() != ["0", "1"]:
            raise RuntimeError("Expected NUMA interleave across nodes 0 and 1")
    return expected


def host_memory_counters():
    # System-wide Linux counters (not attribution to this inference process).
    wanted = {"numa_pages_migrated", "numa_hint_faults", "numa_hint_faults_local", "pgfault", "pgmajfault", "pswpin", "pswpout"}
    counters = {key: int(value) for key, value in (line.split() for line in Path("/proc/vmstat").read_text().splitlines()) if key in wanted}
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"MemAvailable", "SwapTotal", "SwapFree"}:
            memory[key] = int(value.split()[0])
    return dict(vmstat=counters, memory_kib=memory)


def gate_phase32(previous, identity, sample):
    gate_double_host(previous, identity, sample, control_phase="32")
    for key in ("native_modulation_library_sha256", "native_rms_modulation_library_sha256", "native_rms_square_library_sha256"):
        if previous.get(key) != identity[key]:
            raise RuntimeError(f"Phase 32 binary identity mismatch: {key}")
    for key in ("native_rms_square_calls", "native_rms_modulation_calls"):
        if previous.get(key) != [192, 384, 576, 768]:
            raise RuntimeError(f"Phase 32 coverage mismatch: {key}")


def gate_phase34(previous, identity, sample):
    gate_double_host(previous, identity, sample, control_phase="34")
    for key in ("native_modulation_library_sha256", "native_rms_modulation_library_sha256", "native_rms_square_library_sha256", "native_qk_norm_library_sha256"):
        if previous.get(key) != identity[key]:
            raise RuntimeError(f"Phase 34 binary identity mismatch: {key}")
    for key, expected in (("native_rms_square_calls", [192, 384, 576, 768]), ("native_rms_modulation_calls", [192, 384, 576, 768]), ("native_qk_norm_calls", [96, 192, 288, 384])):
        if previous.get(key) != expected:
            raise RuntimeError(f"Phase 34 coverage mismatch: {key}")


def gate_phase35(previous, identity, sample, mode):
    gate_double_host(previous, identity, sample, control_phase="35")
    for key in ("native_modulation_library_sha256", "native_rms_modulation_library_sha256", "native_rms_square_library_sha256", "native_qk_norm_library_sha256", "native_qk_rope_library_sha256"):
        if previous.get(key) != identity[key]:
            raise RuntimeError(f"Phase 35 binary identity mismatch: {key}")
    for key, expected in (
        ("native_rms_square_calls", [192, 384, 576, 768]),
        ("native_rms_modulation_calls", [192, 384, 576, 768]),
        ("native_qk_norm_calls", [96, 192, 288, 384]),
        ("native_qk_rope_calls", [96, 192, 288, 384]),
        ("native_qk_rope_mode", mode),
    ):
        if previous.get(key) != expected:
            raise RuntimeError(f"Phase 35 coverage or mode mismatch: {key}")


def gate_phase36(previous, identity, sample, mode):
    gate_double_host(previous, identity, sample, control_phase="36")
    for key in (
        "native_modulation_library_sha256",
        "native_rms_modulation_library_sha256",
        "native_rms_square_library_sha256",
        "native_qk_norm_library_sha256",
        "native_qk_rope_library_sha256",
        "native_rms_variance_library_sha256",
    ):
        if previous.get(key) != identity[key]:
            raise RuntimeError(f"Phase 36 binary identity mismatch: {key}")
    for key, expected in (
        ("native_rms_variance_calls", {"modulation": [192, 384, 576, 768], "Q/K": [96, 192, 288, 384]}),
        ("native_rms_modulation_calls", [192, 384, 576, 768]),
        ("native_qk_norm_calls", [96, 192, 288, 384]),
        ("native_qk_rope_calls", [96, 192, 288, 384]),
        ("native_qk_rope_mode", mode),
    ):
        if previous.get(key) != expected:
            raise RuntimeError(f"Phase 36 coverage or mode mismatch: {key}")


def gate_phase38(previous, identity, sample, mode, control_phase="38"):
    gate_double_host(previous, identity, sample, control_phase=control_phase)
    for key in (
        "native_modulation_library_sha256",
        "native_rms_modulation_library_sha256",
        "native_rms_square_library_sha256",
        "native_qk_norm_library_sha256",
        "native_qk_rope_library_sha256",
        "native_rms_variance_library_sha256",
        "native_rms_full_library_sha256",
    ):
        if previous.get(key) != identity[key]:
            raise RuntimeError(f"Phase {control_phase} binary identity mismatch: {key}")
    for key, expected in (
        ("native_rms_variance_calls", {"modulation": [0, 0, 0, 0], "Q/K": [96, 192, 288, 384]}),
        ("native_rms_full_calls", [192, 384, 576, 768]),
        ("native_rms_modulation_calls", [192, 384, 576, 768]),
        ("native_qk_norm_calls", [96, 192, 288, 384]),
        ("native_qk_rope_calls", [96, 192, 288, 384]),
        ("native_qk_rope_mode", mode),
    ):
        if previous.get(key) != expected:
            raise RuntimeError(f"Phase {control_phase} coverage or mode mismatch: {key}")


def gate_phase39(previous, identity, sample, mode, control_phase="39"):
    gate_phase38(previous, identity, sample, mode, control_phase=control_phase)
    if previous.get("native_moe_activation_library_sha256") != identity["native_moe_activation_library_sha256"]:
        raise RuntimeError("Phase 39 activation binary identity mismatch")
    if previous.get("native_moe_activation_calls") != [6091, 12218, 18358, 24499]:
        raise RuntimeError("Phase 39 activation coverage mismatch")


def gate_phase40(previous, identity, sample, mode, control_phase="40"):
    gate_phase39(previous, identity, sample, mode, control_phase=control_phase)
    if previous.get("native_moe_dispatch_library_sha256") != identity["native_moe_dispatch_library_sha256"]:
        raise RuntimeError("Phase 40 dispatch binary identity mismatch")
    if previous.get("native_moe_dispatch_calls") != [48, 96, 144, 192]:
        raise RuntimeError("Phase 40 dispatch coverage mismatch")


def gate_phase41(previous, identity, sample, mode, control_phase="41"):
    gate_phase40(previous, identity, sample, mode, control_phase=control_phase)
    if previous.get("native_router_groups_library_sha256") != identity["native_router_groups_library_sha256"]:
        raise RuntimeError("Phase 41 router library identity mismatch")
    if previous.get("native_router_groups_calls") != [48, 96, 144, 192]:
        raise RuntimeError("Phase 41 router coverage mismatch")


def gate_phase42(previous, identity, sample, mode, control_phase="42"):
    gate_phase41(previous, identity, sample, mode, control_phase=control_phase)
    if previous.get("native_moe_activation_lut_library_sha256") != identity["native_moe_activation_lut_library_sha256"]:
        raise RuntimeError("Phase 42 LUT library identity mismatch")
    if previous.get("native_moe_activation_lut_calls") != previous["native_moe_activation_calls"]:
        raise RuntimeError("Phase 42 LUT coverage mismatch")


def gate_phase43(previous, identity, sample, mode):
    gate_phase42(previous, identity, sample, mode, control_phase="43")
    if previous.get("native_shared_activation_calls") != [48, 96, 144, 192]:
        raise RuntimeError("Phase 43 shared expert activation coverage mismatch")


def parse_native_shared_activation(log):
    calls = [int(n) for n in re.findall(r"LingBot native SM70 shared expert activation cumulative calls: (\d+)", log)]
    if calls != [48, 96, 144, 192]:
        raise RuntimeError("Expected one native shared expert activation per transformer block")
    return calls


def parse_native_moe_activation_lut(log):
    calls = [int(n) for n in re.findall(r"LingBot native SM70 LUT activation cumulative calls: (\d+)", log)]
    if calls != parse_native_moe_activation(log):
        raise RuntimeError("Expected LUT activation at every routed expert")
    return calls


def parse_native_router_groups(log):
    calls = [int(n) for n in re.findall(r"LingBot native SM70 router groups cumulative calls: (\d+)", log)]
    if calls != [48, 96, 144, 192]:
        raise RuntimeError("Expected native router groups in every transformer block")
    return calls


def parse_native_moe_dispatch(log):
    calls = [int(n) for n in re.findall(r"LingBot native SM70 expert dispatch cumulative calls: (\d+)", log)]
    if calls != [48, 96, 144, 192]:
        raise RuntimeError("Expected one native dispatch per transformer block")
    return calls


def parse_native_moe_activation(log):
    calls = [int(n) for n in re.findall(r"LingBot native SM70 expert activation cumulative calls: (\d+)", log)]
    blocks = [int(n) for n in re.findall(r"LingBot native SM70 weighted combine cumulative calls: (\d+)", log)]
    if blocks != [48, 96, 144, 192] or len(calls) != 4:
        raise RuntimeError("Expected native activation coverage in all four DiT passes")
    if any(n - prev < 48 for prev, n in zip([0, *calls[:-1]], calls)):
        raise RuntimeError("Missing native expert activation launches")
    return calls


def parse_native_full_qk(log):
    calls = [int(n) for n in re.findall(r"LingBot native SM70 full Q/K cumulative launches: (\d+)", log)]
    if calls != [48, 96, 144, 192]:
        raise RuntimeError("Expected one full Q/K launch per block")
    return calls


def parse_native_full_rms(log):
    calls = [int(n) for n in re.findall(r"LingBot native SM70 full RMS modulation cumulative calls: (\d+)", log)]
    if calls != [192, 384, 576, 768]:
        raise RuntimeError("Expected full RMS modulation on every block")
    return calls


def parse_native_variance(log, full_qk=False, full_rms=False):
    result = {}
    for label, expected in (("modulation", [0, 0, 0, 0] if full_rms else [192, 384, 576, 768]), ("Q/K", [0, 0, 0, 0] if full_qk else [96, 192, 288, 384])):
        calls = [int(n) for n in re.findall(rf"LingBot native SM70 {label} variance cumulative calls: (\d+)", log)]
        if calls != expected:
            raise RuntimeError(f"Expected native {label} variance on every block")
        result[label] = calls
    square_calls = [int(n) for n in re.findall(r"LingBot native SM70 RMS square cumulative calls: (\d+)", log)]
    if square_calls != [0, 0, 0, 0]:
        raise RuntimeError("Unexpected intermediate standalone square calls in native variance run")
    return result


def parse_native_qk_rope(log, mode):
    calls = [(int(n), int(m)) for n, m in re.findall(r"LingBot native SM70 Q/K RoPE cumulative calls: (\d+), mode=(\d+)", log)]
    if calls != [(n, mode) for n in (96, 192, 288, 384)]:
        raise RuntimeError("Expected native Q/K RoPE on every block with selected contraction mode")
    return [n for n, _ in calls]


def parse_native_qk_norm(log):
    calls = [int(n) for n in re.findall(r"LingBot native SM70 Q/K norm cumulative calls: (\d+)", log)]
    if calls != [96, 192, 288, 384]:
        raise RuntimeError("Expected native Q/K normalization for every block")
    return calls


def parse_attention_metadata(log):
    calls = [int(n) for n in re.findall(r"LingBot skipped attention metadata cumulative calls: (\d+)", log)]
    if calls != [48, 96, 144, 192]:
        raise RuntimeError("Expected attention metadata bypass for every block")
    return calls


def parse_native_square(log):
    calls = [int(n) for n in re.findall(r"LingBot native SM70 RMS square cumulative calls: (\d+)", log)]
    if calls != [192, 384, 576, 768]:
        raise RuntimeError("Expected native RMS square for every modulation epilogue")
    return calls


def parse_native_modulation(log, rms=False):
    label = "RMS modulation" if rms else "modulation"
    calls = [int(n) for n in re.findall(rf"LingBot native SM70 {label} cumulative calls: (\d+)", log)]
    if calls != [192, 384, 576, 768]:
        raise RuntimeError("Expected four native modulation epilogues for every block")
    return calls


def parse_final_modulation_probe(log):
    steps = [json.loads(line) for line in re.findall(r"LingBot final modulation probe: (.+)", log)]
    expected_rows = {"1", "8", "16", "32", "64", "128", "256", "512", "1024"}
    if len(steps) != 4:
        raise RuntimeError("Expected four final modulation probes")
    for step in steps:
        if (step["tokens"], step["width"], step["dtype"]) != (20896, 4096, "torch.float32") or set(step["rows"]) != expected_rows:
            raise RuntimeError("Unexpected final modulation shape or incomplete probe")
        if not isinstance(step["uniform"], bool) or not 0 <= step["full_ms"] < float("inf"):
            raise RuntimeError("Invalid final modulation probe result")
        for row in step["rows"].values():
            if not isinstance(row["exact"], bool) or not 0 <= row["ms"] < float("inf"):
                raise RuntimeError("Invalid final modulation candidate result")
    exact = sorted(int(row) for row in expected_rows if all(step["uniform"] and step["rows"][row]["exact"] for step in steps))
    return dict(steps=steps, exact_rows_all_steps=exact)


def parse_owned_checkpoint(log):
    matches = re.findall(r"LingBot owned checkpoint active: files=(\d+), rss_kib=(\d+), anon_kib=(\d+), file_kib=(\d+), swap_kib=(\d+)", log)
    if len(matches) != 1 or int(matches[0][0]) != 13:
        raise RuntimeError("Expected all thirteen independently owned checkpoint shards")
    return dict(zip(("files", "rss_kib", "anon_kib", "file_kib", "swap_kib"), map(int, matches[0])))


def process_memory(pid):
    fields = {"VmRSS", "RssAnon", "RssFile", "RssShmem", "VmSwap", "VmHWM"}
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    except ProcessLookupError:
        return {}
    except FileNotFoundError:
        return {}
    return {key: int(value.split()[0]) for line in lines for key, _, value in [line.partition(":")] if key in fields}


def parse_raw_host_pack(log, count):
    rows = [tuple(map(int, row)) for row in re.findall(r"LingBot raw host pack profile: calls=(\d+), minor_faults=(\d+), major_faults=(\d+)", log)]
    if [row[0] for row in rows] != [48] + [48 - count] * 3:
        raise RuntimeError("Raw host pack must cover every transferred block")
    return [dict(calls=calls, minor_faults=minor, major_faults=major) for calls, minor, major in rows]


def gate_compact_residency(previous, control_identity, sample, owned=False):
    phase = "27" if owned else "23"
    gate_double_host(previous, control_identity, sample, control_phase=phase)
    if previous.get("compact_modulation") != dict(rows=128, tokens=20896, width=12288, storage_bytes=49152, steps=4):
        raise RuntimeError(f"Phase {phase} must confirm all four compact projections")
    if owned and previous.get("owned_checkpoint", {}).get("files") != 13:
        raise RuntimeError("Phase 27 must confirm all thirteen independently owned shards")
    assert_projected_capacity(20, previous, sample)


def gate_compact_probe(probe, probe_identity, sample):
    if (
        not probe
        or probe.get("commit") != "b86b56dfce6e22d394467553fd225231aa74349d"
        or not probe.get("accepted")
        or not probe.get("diagnostic_timing_not_comparable")
        or probe.get("decoded_sha256") != ANCHOR
        or probe.get("resident_blocks") != 18
        or probe.get("gpu_uuid") != sample["uuid"]
        or probe.get("gpu_total_mib") != sample["total"]
    ):
        raise RuntimeError("Provide accepted Phase 22 diagnostic summary on the same GPU")
    for key in ("workload", "timing_only", "cpu_affinity", "boot_id", "native_combine_library_sha256"):
        if probe.get(key) != probe_identity[key]:
            raise RuntimeError(f"Phase 22 probe mismatch: {key}")
    evidence = probe.get("compact_modulation_probe", {})
    steps = evidence.get("steps", [])
    if len(steps) != 4 or not all(step.get("128") is True for step in steps) or 128 not in evidence.get("exact_rows_all_steps", []) or evidence.get("storage_bytes") != [49152] * 4:
        raise RuntimeError("Phase 22 must verify 128-row projection at every timestep")


def parse_compact_modulation(log):
    rows = re.findall(r"LingBot compact modulation active: rows=(\d+), tokens=(\d+), width=(\d+), storage_bytes=(\d+)", log)
    if rows != [("128", "20896", "12288", "49152")] * 4:
        raise RuntimeError("Expected four 128-row compact projections")
    return dict(rows=128, tokens=20896, width=12288, storage_bytes=49152, steps=4)


def parse_compact_modulation_probe(log):
    steps = [json.loads(line) for line in re.findall(r"LingBot compact modulation probe: (.+)", log)]
    storage = [int(value) for value in re.findall(r"LingBot compact modulation storage: bytes=(\d+)", log)]
    candidates = {str(rows) for rows in (1, 8, 16, 32, 64, 128, 256, 512, 1024)}
    if len(steps) != 4 or storage != [49152] * 4:
        raise RuntimeError("Expected four compact modulation probes and FP32 single-row storage")
    if any(set(step) != candidates or any(type(value) is not bool for value in step.values()) for step in steps):
        raise RuntimeError("Incomplete compact modulation shape probe")
    exact_rows = sorted(int(rows) for rows in candidates if all(step[rows] for step in steps))
    return dict(steps=steps, exact_rows_all_steps=exact_rows, storage_bytes=storage)


def parse_broadcast_modulation(log):
    rows = re.findall(r"LingBot broadcast modulation active: tokens=(\d+), width=(\d+), dtype=torch\.(float16|float32), verify_s=([0-9.]+)", log)
    if len(rows) != 4 or any((int(tokens), int(width)) != (20896, 12288) for tokens, width, _, _ in rows):
        raise RuntimeError("Expected broadcast modulation verified for all four steps")
    return [dict(tokens=int(tokens), width=int(width), dtype=dtype, verify_s=float(seconds)) for tokens, width, dtype, seconds in rows]


def parse_breakdown(log, expert_detail=False):
    steps = [json.loads(line) for line in re.findall(r"LingBot breakdown profile: (.+)", log)]
    if len(steps) != 4:
        raise RuntimeError("Expected four breakdown profiles")
    totals = {}
    required = {"pre_attention_modulation", "qkv_projection", "qk_norm_rope", "attention_backend", "attention_out", "between_attention_ffn", "post_ffn_residual"}
    optional = {"router", "routed_experts", "shared_experts", "dense_ffn"}
    if expert_detail:
        required |= {"router", "expert_dispatch", "expert_compute", "expert_combine", "shared_projections", "shared_activation", "shared_down"}
        optional = set()
    for step in steps:
        stages = step["stages"]
        if step["blocks"] != 48 or step["tokens"] != 20896 or not required <= stages.keys() or not stages.keys() <= required | optional:
            raise RuntimeError("Unexpected breakdown coverage or workload")
        if any(stages[name]["calls"] != 48 for name in required):
            raise RuntimeError("Incomplete block breakdown")
        calls = {name: stages.get(name, {}).get("calls", 0) for name in optional}
        if not expert_detail and (calls["router"] != calls["routed_experts"] or calls["router"] + calls["dense_ffn"] != 48 or calls["shared_experts"] > calls["router"]):
            raise RuntimeError("Incomplete expert breakdown")
        for name, entry in stages.items():
            if not 0 < entry["calls"] <= 48 or not 0 <= entry["seconds"] < float("inf"):
                raise RuntimeError("Invalid stage timing")
            total = totals.setdefault(name, {"calls": 0, "seconds": 0.0})
            total["calls"] += entry["calls"]
            total["seconds"] += entry["seconds"]
    return dict(steps=steps, totals=totals)


def parse_parallel_checkpoint(log):
    matches = re.findall(r"LingBot parallel checkpoint active: files=(\d+), workers=4, threads=8, seconds=([0-9.]+), peak_rss_MiB=([0-9.]+), original_threads=(\d+), restored_threads=(\d+)", log)
    if len(matches) != 1 or int(matches[0][0]) != 13:
        raise RuntimeError("Expected all thirteen parallel checkpoint shards and timing")
    files, seconds, rss, original, restored = matches[0]
    if int(original) != 32 or original != restored:
        raise RuntimeError("Expected original 32 intra-op threads restored before LoRA merge")
    return dict(files=int(files), workers=4, threads=8, seconds=float(seconds), peak_rss_mib=float(rss), original_threads=int(original), restored_threads=int(restored))


def parse_vae_cache_boundary(log):
    fields = ("driver_used_mib", "allocated_mib", "reserved_mib", "peak_allocated_mib", "peak_reserved_mib")
    pattern = r"LingBot VAE cache boundary: stage=(\w+)" + "".join(rf", {field}=(\d+)" for field in fields)
    samples = re.findall(pattern, log)
    elapsed = re.findall(r"LingBot pre-VAE cache trim: seconds=([0-9.]+)", log)
    if [sample[0] for sample in samples] != ["before_trim", "after_trim", "after_decode"] or len(elapsed) != 1:
        raise RuntimeError("Missing or unexpected pre-VAE cache trim measurements")
    return dict(
        cache_trim_s=float(elapsed[0]),
        vae_boundary_memory={stage: dict(zip(fields, map(int, values))) for stage, *values in samples},
    )


def inspect_video(path, frames=49):
    metadata = json.loads(command("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames,avg_frame_rate,pix_fmt,codec_name", "-of", "json", str(path)))[
        "streams"
    ][0]
    expected = dict(width=832, height=480, nb_frames=str(frames), avg_frame_rate="24/1", pix_fmt="yuv420p", codec_name="h264")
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


def validate_log(log, count, timing_only, packed=False, native_combine=False, double_host=False, text_one_way=False, vae_one_way=False, parallel_checkpoint=False):
    if "eager 1CatRT (vendored kernel)" not in log or "LingBot VAE mixed precision: FP16 decoder Conv3d" not in log:
        raise RuntimeError("Expected vendored attention and mixed VAE not confirmed")
    if f"LingBot reference residency: count={count}," not in log:
        raise RuntimeError("Requested residency not confirmed")
    host_label = "two pinned blocks" if double_host else "one pinned block"
    if packed and (f"LingBot packed reference staging: {host_label}, two reusable device slots" not in log or (not timing_only and log.count("LingBot packed staging profile:") != 4)):
        raise RuntimeError("Packed staging backend not confirmed")
    if native_combine:
        calls = [int(x) for x in re.findall(r"LingBot native SM70 weighted combine cumulative calls: (\d+)", log)]
        if "LingBot native SM70 weighted combine active" not in log or len(calls) != 4 or not all(b > a for a, b in zip([0] + calls, calls)):
            raise RuntimeError("Native SM70 weighted combine not confirmed across four steps")
    if double_host:
        speculative = [int(x) for x in re.findall(r"LingBot double host profile: speculative_packs=(\d+)", log)]
        if speculative != [47] + [47 - count] * 3:
            raise RuntimeError(f"Unexpected double host speculative pack counts: {speculative}")
    if text_one_way and log.count("LingBot one-way Qwen3VL text encoding active") != 1:
        raise RuntimeError("Expected one-way Qwen3VL text encoder exactly once")
    if vae_one_way and log.count("LingBot one-way VAE decode active:") != 1:
        raise RuntimeError("Expected one-way VAE decode exactly once")
    if parallel_checkpoint and log.count("LingBot parallel checkpoint active:") != 1:
        raise RuntimeError("Expected parallel checkpoint loader exactly once")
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


def supervised_run(args, log_file, telemetry, initial, host_profile=False, timeout_s=480):
    samples = [initial]
    start = time.monotonic()
    with log_file.open("a") as log, telemetry.open("w") as trace:

        def record(sample):
            trace.write(json.dumps(dict(sample, elapsed_s=time.monotonic() - start)) + "\n")
            trace.flush()

        record(initial)
        process = subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                if time.monotonic() - start > timeout_s:
                    raise RuntimeError("Eight-minute inference timeout" if timeout_s == 480 else f"Inference timeout ({timeout_s} seconds)")
                sample = gpu_sample()
                if host_profile:
                    sample["process_memory_kib"] = process_memory(process.pid)
                    sample["host_memory"] = host_memory_counters()
                record(sample)
                samples.append(sample)
                assert_device(sample)
                if sample["uuid"] != initial["uuid"]:
                    raise RuntimeError("GPU identity changed")
                if any(not in_group(pid, process.pid) for pid in gpu_pids()):
                    raise RuntimeError("Other GPU compute process detected; aborting only this benchmark")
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
    parser.add_argument("--packed", action="store_true", help="Phase 14 packed reusable staging; higher counts require an accepted previous run")
    parser.add_argument("--capture-moe", action="store_true", help="Phase 15 one-block real routed expert capture, separate local PT file")
    parser.add_argument("--native-combine", action="store_true", help="Phase 15D/E packed 16/18-resident native weighted combine pilot")
    parser.add_argument("--trim-vae-cache", action="store_true", help="Phase 15F same-count test: release unused PyTorch CUDA cache before VAE decoding")
    parser.add_argument("--double-host", action="store_true", help="Phase 16A two pinned host buffers and speculative host packing at fixed residency")
    parser.add_argument("--capture-qkv", action="store_true", help="Phase 16B one-shot actual QKV projection replay capture")
    parser.add_argument("--text-one-way", action="store_true", help="Phase 17A full video pilot of one-way Qwen3VL text encoding")
    parser.add_argument("--vae-one-way", action="store_true", help="Phase 18 decoder-only one-way VAE transfer")
    parser.add_argument("--parallel-checkpoint", action="store_true", help="Phase 19B scoped four-shard parallel checkpoint loading with eight intra-op threads")
    parser.add_argument("--profile-breakdown", action="store_true", help="Phase 20 diagnostic: fine-grained compute-stream intervals")
    parser.add_argument("--broadcast-modulation", action="store_true", help="Phase 21: verify timestep rows and broadcast one row in every block")
    parser.add_argument("--probe-compact-modulation", action="store_true", help="Phase 22 diagnostic: compare smaller projection shapes and release expanded storage")
    parser.add_argument("--compact-modulation", action="store_true", help="Phase 23: use the verified 128-row projection")
    parser.add_argument("--compact-probe-result", type=Path, help="Accepted Phase 22 diagnostic summary.json")
    parser.add_argument("--raw-host-pack", action="store_true", help="Phase 25: direct physical byte copies into the existing pinned host slots")
    parser.add_argument("--numa-policy", choices=("default", "interleave"), help="Phase 26 matched child memory-policy A/B on the two-node host")
    parser.add_argument("--owned-checkpoint", action="store_true", help="Phase 27: detach same-dtype safetensors from source mappings")
    parser.add_argument("--probe-final-modulation", action="store_true", help="Phase 29 diagnostic: compare compact final output modulation projections")
    parser.add_argument("--native-modulation", action="store_true", help="Phase 30: fuse affine and gated residual epilogues on SM70")
    parser.add_argument("--native-rms-modulation", action="store_true", help="Phase 31: fuse FP32 RMS normalization epilogue with modulation")
    parser.add_argument("--native-rms-square", action="store_true", help="Phase 32: fuse half-to-float conversion and FP32 square")
    parser.add_argument("--skip-attention-metadata", action="store_true", help="Phase 33: skip unused CUDA sequence metadata on external dense attention")
    parser.add_argument("--native-qk-norm", action="store_true", help="Phase 34: fuse Q/K RMS epilogue and conversion for Torch complex RoPE")
    parser.add_argument("--native-qk-rope-mode", type=int, choices=range(9), help="Phase 35: fuse Q/K norm and RoPE using tested contraction mode")
    parser.add_argument("--native-rms-variance", action="store_true", help="Phase 36: fuse RMS square and exact-order mean at widths 128/2048")
    parser.add_argument("--native-qk-full", action="store_true", help="Phase 37: combine Q/K RMS and RoPE in a single kernel launch")
    parser.add_argument("--native-rms-full", action="store_true", help="Phase 38: fully fuse 2048-wide RMS and modulation")
    parser.add_argument("--native-moe-activation", action="store_true", help="Phase 39: fuse routed expert split SwiGLU in place")
    parser.add_argument("--native-moe-dispatch", action="store_true", help="Phase 40: native sorted-route expert dispatch")
    parser.add_argument("--native-router-groups", action="store_true", help="Phase 41: native correction, group scores and masking")
    parser.add_argument("--native-moe-activation-lut", action="store_true", help="Phase 42: exact PyTorch FP16 SiLU lookup table")
    parser.add_argument("--native-shared-activation", action="store_true", help="Phase 43: reuse the exact FP16 LUT for the shared expert")
    parser.add_argument("--profile-current-breakdown", action="store_true", help="Phase 44: detailed Phase 43 compute-stream diagnostic")
    args = parser.parse_args()
    if args.profile_current_breakdown and (not args.native_shared_activation or args.profile_breakdown or args.timing_only):
        parser.error("Current breakdown requires Phase 43 in profiling mode")
    if args.native_shared_activation and not args.native_moe_activation_lut:
        parser.error("Native shared activation requires Phase 42")
    if args.native_moe_activation_lut and not args.native_router_groups:
        parser.error("Native LUT activation requires Phase 41")
    if args.native_router_groups and not args.native_moe_dispatch:
        parser.error("Native router groups requires Phase 40")
    if args.native_moe_dispatch and not args.native_moe_activation:
        parser.error("Native expert dispatch requires Phase 39")
    if args.native_moe_activation and not args.native_rms_full:
        parser.error("Native expert activation requires Phase 38")
    if args.native_rms_full and (not args.native_rms_variance or args.native_qk_full):
        parser.error("Full RMS modulation requires Phase 36 without the Phase 37 Q/K pilot")
    if args.native_qk_full and (not args.native_rms_variance or args.native_qk_rope_mode != 4):
        parser.error("Full native Q/K requires Phase 36 with RoPE mode 4")
    if args.native_rms_variance and args.native_qk_rope_mode is None:
        parser.error("Native RMS variance requires Phase 35 fused Q/K RoPE")
    if args.native_qk_rope_mode is not None and not args.native_qk_norm:
        parser.error("Native Q/K RoPE requires Phase 34 native Q/K norm")
    if args.native_qk_norm and (not args.native_rms_square or args.skip_attention_metadata):
        parser.error("Native Q/K norm requires the Phase 32 configuration without attention metadata bypass")
    if args.skip_attention_metadata and not args.native_rms_square:
        parser.error("Attention metadata bypass requires Phase 32 native RMS square")
    if args.native_rms_square and not args.native_rms_modulation:
        parser.error("Native RMS square requires the Phase 31 native RMS modulation flag")
    if args.native_rms_modulation and not args.native_modulation:
        parser.error("Native RMS modulation requires the Phase 30 native modulation flag")
    if args.native_modulation and (args.resident != 18 or not args.owned_checkpoint or args.probe_final_modulation):
        parser.error("Native modulation requires the Phase 27 configuration at 18 residents without probes")
    if args.probe_final_modulation and (args.resident != 18 or not args.owned_checkpoint):
        parser.error("Final modulation probe requires Phase 27 at 18 residents")
    if args.owned_checkpoint and (args.resident not in {18, 20} or not args.compact_modulation or args.raw_host_pack or args.numa_policy or args.compact_probe_result):
        parser.error("Owned checkpoint requires Phase 23 for 18 or Phase 27 for 20 residents without other experimental flags")
    if args.numa_policy and (args.resident != 18 or not args.compact_modulation or args.raw_host_pack or args.compact_probe_result):
        parser.error("NUMA comparison requires accepted Phase 23 at 18 residents with ordinary host packing")
    if args.raw_host_pack and (args.resident != 18 or not args.compact_modulation or args.compact_probe_result):
        parser.error("Raw host pack requires accepted Phase 23 at 18 residents")
    if args.resident == 20 and not args.compact_modulation:
        parser.error("20 residents require the validated Phase 23 compact modulation configuration")
    if args.compact_modulation and (
        not args.broadcast_modulation or args.probe_compact_modulation or (args.resident == 18 and not (args.raw_host_pack or args.numa_policy or args.owned_checkpoint or args.compact_probe_result))
    ):
        parser.error("Compact modulation requires broadcast, Phase 22 evidence for 18 residents, and no probe")
    if args.compact_probe_result and (not args.compact_modulation or args.resident != 18):
        parser.error("Compact probe result is only required for Phase 23")
    if args.probe_compact_modulation and not args.broadcast_modulation:
        parser.error("Compact modulation probe requires Phase 21 broadcast modulation")
    if args.broadcast_modulation and (not args.parallel_checkpoint or args.profile_breakdown):
        parser.error("Broadcast modulation requires the Phase 19B control without diagnostic breakdown")
    if args.profile_breakdown and not args.parallel_checkpoint:
        parser.error("Breakdown requires the validated Phase 19B configuration")
    if args.parallel_checkpoint and not args.vae_one_way:
        parser.error("Parallel checkpoint pilot requires validated Phase 18 configuration")
    if args.vae_one_way and not args.text_one_way:
        parser.error("One-way VAE pilot requires validated Phase 17A one-way text configuration")
    if args.text_one_way and (not args.double_host or args.capture_qkv or args.capture_moe):
        parser.error("One-way text pilot requires validated double-host inference without captures")
    if args.capture_qkv and (not args.double_host or args.capture_moe):
        parser.error("QKV capture requires the validated 18-resident double-host configuration")
    if args.double_host and not args.trim_vae_cache:
        parser.error("Double host test requires the validated 18-resident cache-trim configuration")
    if args.trim_vae_cache and (not args.native_combine or args.resident not in {18, 20}):
        parser.error("Pre-VAE cache trim requires the validated packed 18-resident native combine configuration")
    if args.native_combine and (not args.packed or args.resident not in {16, 18, 20} or args.timing_only or args.capture_moe):
        parser.error("Native combine requires packed 16/18-resident profiled workload")
    if args.capture_moe and (not args.packed or args.resident != 12 or args.timing_only):
        parser.error("MoE capture uses the packed 12-resident diagnostic workload")
    phase12 = args.phase12.resolve()
    original_log = (phase12 / "combined.log").read_text()
    request = phase12_request(original_log)
    config = candidate_config(json.loads((phase12 / "config.json").read_text()), args.resident, args.timing_only, args.packed)

    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(ROOT), CUDA_HOME="/usr/local/cuda-12.9", PROFILING_DEBUG_LEVEL="2")
    os.environ.pop("LINGBOT_EXTERNAL_ATTENTION_ADAPTER", None)
    if args.parallel_checkpoint and any(os.environ.get(key) is not None for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("Unset OMP_NUM_THREADS and MKL_NUM_THREADS to match Phase 18 before running the scoped pilot")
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
    control_identity = dict(identity)
    if args.native_combine:
        library = ROOT / "lightx2v/models/networks/lingbot_video/infer/libv100_moe_combine.so"
        if not library.is_file():
            raise RuntimeError("Build the native SM70 combine library before running")
        config["lingbot_v100_native_moe_combine"] = True
        identity["workload"] = fingerprint(config, request)
        identity["native_combine_library_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
    native_control_identity = dict(identity)
    if args.trim_vae_cache:
        config["lingbot_trim_cache_before_vae"] = True
        identity["workload"] = fingerprint(config, request)
    double_host_control_identity = dict(identity)
    if args.double_host:
        config["lingbot_reference_double_host"] = True
        identity["workload"] = fingerprint(config, request)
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
    if args.vae_one_way:
        config["lingbot_qwen_one_way_text"] = True
        identity["workload"] = fingerprint(config, request)
        if not args.parallel_checkpoint:
            gate_double_host(previous, identity, gpu, control_phase="17a")
        config["lingbot_vae_one_way_decode"] = True
        identity["workload"] = fingerprint(config, request)
        if args.parallel_checkpoint:
            if not (args.profile_breakdown or args.broadcast_modulation):
                gate_double_host(previous, identity, gpu, control_phase="18")
            config["lingbot_parallel_checkpoint"] = True
            identity["workload"] = fingerprint(config, request)
            if args.profile_breakdown or args.broadcast_modulation:
                if not (args.probe_compact_modulation or args.compact_modulation):
                    gate_double_host(previous, identity, gpu, control_phase="19b")
                config["lingbot_profile_breakdown" if args.profile_breakdown else "lingbot_broadcast_modulation"] = True
                identity["workload"] = fingerprint(config, request)
                if args.probe_compact_modulation or args.compact_modulation:
                    if args.resident != 20 and not (args.raw_host_pack or args.numa_policy or args.owned_checkpoint):
                        gate_double_host(previous, identity, gpu, control_phase="21")
                    if args.compact_modulation:
                        if args.resident != 20 and not (args.raw_host_pack or args.numa_policy or args.owned_checkpoint):
                            probe_identity = dict(identity, workload=fingerprint(dict(config, lingbot_probe_compact_modulation=True), request))
                            gate_compact_probe(json.loads(args.compact_probe_result.read_text()), probe_identity, gpu)
                        config["lingbot_compact_modulation"] = True
                    else:
                        config["lingbot_probe_compact_modulation"] = True
                    identity["workload"] = fingerprint(config, request)
                    if args.resident == 20 and not args.owned_checkpoint:
                        gate_compact_residency(previous, identity, gpu)
                    if args.numa_policy:
                        gate_double_host(previous, identity, gpu, control_phase="23")
                    if args.owned_checkpoint:
                        if args.resident == 18 and not (args.probe_final_modulation or args.native_modulation):
                            gate_double_host(previous, identity, gpu, control_phase="23")
                        config["lingbot_owned_checkpoint"] = True
                        identity["workload"] = fingerprint(config, request)
                        if args.resident == 20:
                            gate_compact_residency(previous, identity, gpu, owned=True)
                        if args.native_modulation:
                            if not args.native_rms_modulation:
                                gate_double_host(previous, identity, gpu, control_phase="27")
                            library = ROOT / "lightx2v/models/networks/lingbot_video/infer/libv100_modulation.so"
                            if not library.is_file():
                                raise RuntimeError("Build the native SM70 modulation library before running")
                            config["lingbot_v100_native_modulation"] = True
                            identity["workload"] = fingerprint(config, request)
                            identity["native_modulation_library_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
                            if args.native_rms_modulation:
                                if not args.native_rms_square:
                                    gate_double_host(previous, identity, gpu, control_phase="30")
                                    if previous.get("native_modulation_library_sha256") != identity["native_modulation_library_sha256"] or previous.get("native_modulation_calls") != [
                                        192,
                                        384,
                                        576,
                                        768,
                                    ]:
                                        raise RuntimeError("Phase 30 native modulation identity or coverage mismatch")
                                rms_library = ROOT / "lightx2v/models/networks/lingbot_video/infer/libv100_rms_modulation.so"
                                if not rms_library.is_file():
                                    raise RuntimeError("Build the native SM70 RMS modulation library before running")
                                config["lingbot_v100_native_rms_modulation"] = True
                                identity["workload"] = fingerprint(config, request)
                                identity["native_rms_modulation_library_sha256"] = hashlib.sha256(rms_library.read_bytes()).hexdigest()
                                if args.native_rms_square:
                                    if not (args.skip_attention_metadata or args.native_qk_norm):
                                        gate_double_host(previous, identity, gpu, control_phase="31")
                                        for key in ("native_modulation_library_sha256", "native_rms_modulation_library_sha256"):
                                            if previous.get(key) != identity[key]:
                                                raise RuntimeError(f"Phase 31 binary identity mismatch: {key}")
                                        if previous.get("native_rms_modulation_calls") != [192, 384, 576, 768]:
                                            raise RuntimeError("Phase 31 RMS modulation coverage mismatch")
                                    square_library = ROOT / "lightx2v/models/networks/lingbot_video/infer/libv100_rms_square.so"
                                    if not square_library.is_file():
                                        raise RuntimeError("Build the native SM70 RMS square library before running")
                                    config["lingbot_v100_native_rms_square"] = True
                                    identity["workload"] = fingerprint(config, request)
                                    identity["native_rms_square_library_sha256"] = hashlib.sha256(square_library.read_bytes()).hexdigest()
                                    if args.skip_attention_metadata:
                                        gate_phase32(previous, identity, gpu)
                                        config["lingbot_skip_attention_metadata"] = True
                                        identity["workload"] = fingerprint(config, request)
                                    if args.native_qk_norm:
                                        if args.native_qk_rope_mode is None:
                                            gate_phase32(previous, identity, gpu)
                                        qk_library = ROOT / "lightx2v/models/networks/lingbot_video/infer/libv100_qk_norm.so"
                                        if not qk_library.is_file():
                                            raise RuntimeError("Build the native SM70 Q/K normalization library before running")
                                        config["lingbot_v100_native_qk_norm"] = True
                                        identity["workload"] = fingerprint(config, request)
                                        identity["native_qk_norm_library_sha256"] = hashlib.sha256(qk_library.read_bytes()).hexdigest()
                                        if args.native_qk_rope_mode is not None:
                                            if not args.native_rms_variance:
                                                gate_phase34(previous, identity, gpu)
                                            rope_library = ROOT / "lightx2v/models/networks/lingbot_video/infer/libv100_qk_rope.so"
                                            if not rope_library.is_file():
                                                raise RuntimeError("Build the native SM70 Q/K RoPE library before running")
                                            config["lingbot_v100_native_qk_rope_mode"] = args.native_qk_rope_mode
                                            identity["workload"] = fingerprint(config, request)
                                            identity["native_qk_rope_library_sha256"] = hashlib.sha256(rope_library.read_bytes()).hexdigest()
                                            if args.native_rms_variance:
                                                if not (args.native_qk_full or args.native_rms_full):
                                                    gate_phase35(previous, identity, gpu, args.native_qk_rope_mode)
                                                variance_library = ROOT / "lightx2v/models/networks/lingbot_video/infer/libv100_rms_variance.so"
                                                if not variance_library.is_file():
                                                    raise RuntimeError("Build native SM70 variance library before running")
                                                config["lingbot_v100_native_rms_variance"] = True
                                                identity["workload"] = fingerprint(config, request)
                                                identity["native_rms_variance_library_sha256"] = hashlib.sha256(variance_library.read_bytes()).hexdigest()
                                                if args.native_qk_full:
                                                    gate_phase36(previous, identity, gpu, args.native_qk_rope_mode)
                                                    full_library = ROOT / "lightx2v/models/networks/lingbot_video/infer/libv100_qk_full.so"
                                                    if not full_library.is_file():
                                                        raise RuntimeError("Build native SM70 full Q/K library before running")
                                                    config["lingbot_v100_native_qk_full"] = True
                                                    identity["workload"] = fingerprint(config, request)
                                                    identity["native_qk_full_library_sha256"] = hashlib.sha256(full_library.read_bytes()).hexdigest()
                                                if args.native_rms_full:
                                                    if not args.native_moe_activation:
                                                        gate_phase36(previous, identity, gpu, args.native_qk_rope_mode)
                                                    full_rms_library = ROOT / "lightx2v/models/networks/lingbot_video/infer/libv100_rms_full.so"
                                                    if not full_rms_library.is_file():
                                                        raise RuntimeError("Build native SM70 full RMS modulation library before running")
                                                    config["lingbot_v100_native_rms_full"] = True
                                                    identity["workload"] = fingerprint(config, request)
                                                    identity["native_rms_full_library_sha256"] = hashlib.sha256(full_rms_library.read_bytes()).hexdigest()
                                                    if args.native_moe_activation:
                                                        if not args.native_moe_dispatch:
                                                            gate_phase38(previous, identity, gpu, args.native_qk_rope_mode)
                                                        activation_library = ROOT / "lightx2v/models/networks/lingbot_video/infer/libv100_moe_activation.so"
                                                        if not activation_library.is_file():
                                                            raise RuntimeError("Build native SM70 expert activation library before running")
                                                        config["lingbot_v100_native_moe_activation"] = True
                                                        identity["workload"] = fingerprint(config, request)
                                                        identity["native_moe_activation_library_sha256"] = hashlib.sha256(activation_library.read_bytes()).hexdigest()
                                                        if args.native_moe_dispatch:
                                                            if not args.native_router_groups:
                                                                gate_phase39(previous, identity, gpu, args.native_qk_rope_mode)
                                                            dispatch_library = ROOT / "lightx2v/models/networks/lingbot_video/infer/libv100_moe_dispatch.so"
                                                            if not dispatch_library.is_file():
                                                                raise RuntimeError("Build native SM70 expert dispatch library before running")
                                                            config["lingbot_v100_native_moe_dispatch"] = True
                                                            identity["workload"] = fingerprint(config, request)
                                                            identity["native_moe_dispatch_library_sha256"] = hashlib.sha256(dispatch_library.read_bytes()).hexdigest()
                                                            if args.native_router_groups:
                                                                if not args.native_moe_activation_lut:
                                                                    gate_phase40(previous, identity, gpu, args.native_qk_rope_mode)
                                                                router_library = ROOT / "lightx2v/models/networks/lingbot_video/infer/libv100_router_groups.so"
                                                                if not router_library.is_file():
                                                                    raise RuntimeError("Build native SM70 router groups library before running")
                                                                config["lingbot_v100_native_router_groups"] = True
                                                                identity["workload"] = fingerprint(config, request)
                                                                identity["native_router_groups_library_sha256"] = hashlib.sha256(router_library.read_bytes()).hexdigest()
                                                                if args.native_moe_activation_lut:
                                                                    if not args.native_shared_activation:
                                                                        gate_phase41(previous, identity, gpu, args.native_qk_rope_mode)
                                                                    lut_library = ROOT / "lightx2v/models/networks/lingbot_video/infer/libv100_moe_activation_lut.so"
                                                                    if not lut_library.is_file():
                                                                        raise RuntimeError("Build native SM70 LUT activation library before running")
                                                                    config["lingbot_v100_native_moe_activation_lut"] = True
                                                                    identity["workload"] = fingerprint(config, request)
                                                                    identity["native_moe_activation_lut_library_sha256"] = hashlib.sha256(lut_library.read_bytes()).hexdigest()
                                                                    if args.native_shared_activation:
                                                                        if not args.profile_current_breakdown:
                                                                            gate_phase42(previous, identity, gpu, args.native_qk_rope_mode)
                                                                        config["lingbot_v100_native_shared_activation"] = True
                                                                        identity["workload"] = fingerprint(config, request)
                                                                        if args.profile_current_breakdown:
                                                                            gate_phase43(previous, identity, gpu, args.native_qk_rope_mode)
                                                                            config["lingbot_profile_breakdown"] = True
                                                                            config["lingbot_profile_expert_breakdown"] = True
                                                                            identity["workload"] = fingerprint(config, request)
                        if args.probe_final_modulation:
                            gate_double_host(previous, identity, gpu, control_phase="27")
                            config["lingbot_probe_final_modulation"] = True
                            identity["workload"] = fingerprint(config, request)
                    if args.raw_host_pack:
                        gate_double_host(previous, identity, gpu, control_phase="23")
                        config["lingbot_raw_host_pack"] = True
                        identity["workload"] = fingerprint(config, request)
    elif args.capture_qkv or args.text_one_way:
        gate_double_host(previous, identity, gpu, control_phase="16a")
        if args.text_one_way:
            config["lingbot_qwen_one_way_text"] = True
            identity["workload"] = fingerprint(config, request)
    elif args.double_host:
        gate_double_host(previous, double_host_control_identity, gpu)
    elif args.trim_vae_cache:
        gate_vae_cache_trim(previous, native_control_identity, gpu)
    elif args.native_combine and args.resident == 16:
        gate_native_combine(previous, control_identity, gpu)
    else:
        gate_candidate(args.resident, previous, identity, gpu)

    out = (
        ROOT
        / "reference-results"
        / f"performance-phase{'44' if args.profile_current_breakdown else '43' if args.native_shared_activation else '42' if args.native_moe_activation_lut else '41' if args.native_router_groups else '40' if args.native_moe_dispatch else '39' if args.native_moe_activation else '38' if args.native_rms_full else '37' if args.native_qk_full else '36' if args.native_rms_variance else '35' if args.native_qk_rope_mode is not None else '34' if args.native_qk_norm else '33' if args.skip_attention_metadata else '32' if args.native_rms_square else '31' if args.native_rms_modulation else '30' if args.native_modulation else '29' if args.probe_final_modulation else '28' if args.owned_checkpoint and args.resident == 20 else '27' if args.owned_checkpoint else '26a' if args.numa_policy == 'default' else '26b' if args.numa_policy == 'interleave' else '25' if args.raw_host_pack else '24' if args.resident == 20 else '23' if args.compact_modulation else '22' if args.probe_compact_modulation else '21' if args.broadcast_modulation else '20' if args.profile_breakdown else '19b' if args.parallel_checkpoint else '18' if args.vae_one_way else '17a' if args.text_one_way else '16b' if args.capture_qkv else '16a' if args.double_host else '15f' if args.trim_vae_cache else ('15d' if args.resident == 16 else '15e') if args.native_combine else 15 if args.capture_moe else 14 if args.packed else 13}-r{args.resident}-{'timing' if args.timing_only else 'profile'}-{datetime.now():%Y%m%d-%H%M%S}"
    )
    out.mkdir(parents=True)
    capture_kind = "moe" if args.capture_moe else "qkv" if args.capture_qkv else None
    capture_path = out.with_name(out.name + f"-{capture_kind}.pt") if capture_kind else None
    if capture_path is not None:
        if shutil.disk_usage(out.parent).free < 2 * 2**30:
            raise RuntimeError("Need 2 GiB of free disk space for a single local block capture")
        config[f"lingbot_{capture_kind}_capture_path"] = str(capture_path)
    log_file = out / "combined.log"
    summary = dict(identity, gpu_uuid=gpu["uuid"], gpu_total_mib=gpu["total"], resident_blocks=args.resident, accepted=False, phase12_timings_s=stage_times(original_log))
    if args.native_combine:
        summary["control_commit"] = previous["commit"]
        summary["control_timings_s"] = previous["timings_s"]
        summary["control_driver_peak_used_mib"] = previous["driver_peak_used_mib"]
    if args.numa_policy:
        summary["numa_policy_requested"] = args.numa_policy
    if args.profile_breakdown or args.profile_current_breakdown or args.probe_compact_modulation or args.probe_final_modulation:
        summary["diagnostic_timing_not_comparable"] = True
    if capture_path is not None:
        summary[f"{capture_kind}_capture_path"] = str(capture_path)
        summary["diagnostic_timing_not_comparable"] = True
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
    if args.numa_policy:
        # Print the effective policy inside the same child as the inference.
        # exec preserves the supervised process/group and inherited CPU mask.
        cli = ["bash", "-c", 'numactl --show && exec "$@"', "numa-policy", *cli]
        if args.numa_policy == "interleave":
            cli = ["numactl", "--interleave=0,1", *cli]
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
        if args.numa_policy or args.owned_checkpoint:
            summary["host_memory_before"] = host_memory_counters()
        samples = supervised_run(cli, log_file, out / "telemetry.jsonl", before_run, host_profile=args.owned_checkpoint)
        if args.numa_policy or args.owned_checkpoint:
            summary["host_memory_after"] = host_memory_counters()
            before = summary["host_memory_before"]["vmstat"]
            after = summary["host_memory_after"]["vmstat"]
            summary["host_vmstat_delta"] = {key: after[key] - value for key, value in before.items() if key in after}
        summary.update(driver_peak_used_mib=max(s["used"] for s in samples), max_temp_c=max(s["temp"] for s in samples), min_driver_free_mib=min(s["total"] - s["used"] for s in samples))
        completed_log = log_file.read_text()
        if args.numa_policy:
            summary["numa_policy_observed"] = parse_numa_policy(completed_log, args.numa_policy)
        summary.update(validate_log(completed_log, args.resident, args.timing_only, args.packed, args.native_combine, args.double_host, args.text_one_way, args.vae_one_way, args.parallel_checkpoint))
        if args.owned_checkpoint:
            summary["owned_checkpoint"] = parse_owned_checkpoint(completed_log)
            process_samples = [s["process_memory_kib"] for s in samples if s.get("process_memory_kib")]
            if process_samples:
                summary["process_sample_peak_kib"] = {key: max(s.get(key, 0) for s in process_samples) for key in process_samples[0]}
        if args.raw_host_pack:
            summary["raw_host_pack"] = parse_raw_host_pack(completed_log, args.resident)
        if args.compact_modulation:
            summary["compact_modulation"] = parse_compact_modulation(completed_log)
        elif args.broadcast_modulation:
            summary["broadcast_modulation"] = parse_broadcast_modulation(completed_log)
        if args.native_qk_full:
            summary["native_qk_full_launches"] = parse_native_full_qk(completed_log)
        if args.native_qk_rope_mode is not None:
            summary["native_qk_rope_mode"] = args.native_qk_rope_mode
            summary["native_qk_rope_calls"] = parse_native_qk_rope(completed_log, args.native_qk_rope_mode)
        if args.native_qk_norm:
            summary["native_qk_norm_calls"] = parse_native_qk_norm(completed_log)
        if args.skip_attention_metadata:
            summary["skipped_attention_metadata_calls"] = parse_attention_metadata(completed_log)
        if args.native_shared_activation:
            summary["native_shared_activation_calls"] = parse_native_shared_activation(completed_log)
        if args.native_moe_activation_lut:
            summary["native_moe_activation_lut_calls"] = parse_native_moe_activation_lut(completed_log)
        if args.native_router_groups:
            summary["native_router_groups_calls"] = parse_native_router_groups(completed_log)
        if args.native_moe_dispatch:
            summary["native_moe_dispatch_calls"] = parse_native_moe_dispatch(completed_log)
        if args.native_moe_activation:
            summary["native_moe_activation_calls"] = parse_native_moe_activation(completed_log)
            if args.native_moe_dispatch and summary["native_moe_activation_calls"] != previous["native_moe_activation_calls"]:
                raise RuntimeError("Native dispatch changed active expert coverage")
        if args.native_rms_full:
            summary["native_rms_full_calls"] = parse_native_full_rms(completed_log)
        if args.native_rms_variance:
            summary["native_rms_variance_calls"] = parse_native_variance(completed_log, full_qk=args.native_qk_full, full_rms=args.native_rms_full)
        elif args.native_rms_square:
            summary["native_rms_square_calls"] = parse_native_square(completed_log)
        if args.native_rms_modulation:
            summary["native_rms_modulation_calls"] = parse_native_modulation(completed_log, rms=True)
        elif args.native_modulation:
            summary["native_modulation_calls"] = parse_native_modulation(completed_log)
        if args.probe_final_modulation:
            summary["final_modulation_probe"] = parse_final_modulation_probe(completed_log)
        if args.probe_compact_modulation:
            summary["compact_modulation_probe"] = parse_compact_modulation_probe(completed_log)
        if args.profile_breakdown or args.profile_current_breakdown:
            summary["breakdown"] = parse_breakdown(completed_log, expert_detail=args.profile_current_breakdown)
        if args.trim_vae_cache:
            summary.update(parse_vae_cache_boundary(completed_log))
        if args.parallel_checkpoint:
            summary["parallel_checkpoint"] = parse_parallel_checkpoint(completed_log)
            summary["cpu_thread_env"] = {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}
        if args.vae_one_way:
            match = re.search(r"LingBot one-way VAE decode active: uploaded_MiB=([0-9.]+), upload_s=([0-9.]+), decode_s=([0-9.]+), release_s=([0-9.]+)", completed_log)
            if match is None:
                raise RuntimeError("Missing one-way VAE timings")
            summary["vae_one_way"] = dict(zip(("uploaded_mib", "upload_s", "decode_s", "release_s"), map(float, match.groups())))
        if capture_path is not None:
            marker = "MoE" if args.capture_moe else "QKV"
            if not capture_path.is_file() or f"LingBot {marker} operands saved:" not in completed_log:
                raise RuntimeError(f"Expected one real {marker} capture")
            summary[f"{capture_kind}_capture_bytes"] = capture_path.stat().st_size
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
