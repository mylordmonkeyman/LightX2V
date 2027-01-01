"""Phase 63: measure how little packed SM70 residency is needed.

Reuse the exact Phase 62 automatic R18 controls at 97 frames. At 193 frames
measure fresh R12 controls (same scheduler as candidates). At 289 frames,
establish an R0 reference and test an automatic cap of six. No production
policy is changed; the sweep is a measurement, not an online tuning loop.
"""

import argparse
import html
import os
import re
import shutil
import signal
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

import benchmark_v100_auto_residency as auto
import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_moe_streams_video as video
import benchmark_v100_residency as bench
import benchmark_v100_vae_history_video as history
import benchmark_v100_vae_padding_video as padding

PHASE62_COMMIT = "69b98368f2ab21c81e3ecf86814d7446a58ae1a4"
CAPS = {97: (18, 0, 6, 12), 193: (12, 0, 6), 289: (0, 6)}
# 289 frames: attention scales roughly quadratically with token count.
# Only the 289-frame test has the longer watchdog, not other benchmarks.
LONG_TIMEOUT = 900


def name(cap):
    return f"cap-r{cap}"


def validate_source(previous, key, kind, config, request, frames, record):
    folder = previous / key / kind
    if (
        not record["accepted"]
        or not record["video_completed"]
        or profile.read_json(folder / "summary.json") != record
        or profile.read_json(folder / "config.json") != config
        or profile.request_digest(profile.read_json(folder / "request.json")) != profile.request_digest(request)
        or bench.inspect_video(folder / "candidate.mp4", frames) != record["decoded_sha256"]
    ):
        raise RuntimeError(f"{key}/{kind}: invalid Phase 62 provenance")
    return folder


def validate_auto(work, row, cap):
    log = (work / "combined.log").read_text()
    row["stream_coverage"] = video.coverage(log, 2)
    row["padding_coverage"] = padding.padding_coverage(log, True)
    row["history_coverage"] = history.history_coverage(log, True)
    if log.count("LingBot automatic residency scheduler solver warmed") != 1 or log.count("LingBot automatic residency scheduler cache trim:") != 4:
        raise RuntimeError("Missing scheduler memory-management coverage")
    row["auto_validation"] = auto.verify_plan(row, cap, cap)
    waits = re.findall(r"ready_wait_s=([0-9.]+)", log)
    dma = re.findall(r"DMA_s=([0-9.]+)", log)
    copies = re.findall(r"copied_GiB=([0-9.]+)", log)
    free = re.findall(r"scheduler cache trim: reserved_bytes=\d+ -> \d+, free_bytes=(\d+) -> (\d+)", log)
    if any(len(values) != 4 for values in (waits, dma, copies, free)):
        raise RuntimeError("Missing four-step residency measurements")
    row["prefetch"] = {
        "ready_wait_s": list(map(float, waits)),
        "dma_s": list(map(float, dma)),
        "copied_gib": list(map(float, copies)),
        "scheduler_free_before_bytes": [int(a) for a, _ in free],
        "scheduler_free_after_bytes": [int(b) for _, b in free],
    }
    row["requested_cap"] = cap
    row["cap_reached"] = row["resident_blocks"] == cap


def summarize(results):
    report = {}
    for frames, caps in CAPS.items():
        groups = [group for key, group in results.items() if key.endswith(f"-{frames}")]
        ref_name = name(caps[0])
        rows = {}
        for cap in caps:
            pairs = [(g[ref_name], g[name(cap)]) for g in groups if ref_name in g and name(cap) in g and g[ref_name].get("accepted") and g[name(cap)].get("accepted")]
            entry = {"accepted_pairs": len(pairs), "attempted": sum(name(cap) in g for g in groups)}
            if pairs:
                candidates = [b for _, b in pairs]
                entry.update(
                    actual_counts=[b["resident_blocks"] for b in candidates],
                    all_exact_counts=all(b["cap_reached"] for b in candidates),
                    median_total_s=statistics.median(b["timings_s"]["Total Cost"][0] for b in candidates),
                    median_dit_s=statistics.median(b["timings_s"]["Run DiT"][0] for b in candidates),
                    median_dit_ratio=statistics.median(b["timings_s"]["Run DiT"][0] / a["timings_s"]["Run DiT"][0] for a, b in pairs),
                    worst_dit_ratio=max(b["timings_s"]["Run DiT"][0] / a["timings_s"]["Run DiT"][0] for a, b in pairs),
                    median_total_ratio=statistics.median(b["timings_s"]["Total Cost"][0] / a["timings_s"]["Total Cost"][0] for a, b in pairs),
                    peak_driver_mib=max(b["driver_peak_used_mib"] for b in candidates),
                    min_sampled_free_mib=min(b["min_driver_free_mib"] for b in candidates),
                    min_scheduler_free_before_bytes=min(min(b["prefetch"]["scheduler_free_before_bytes"]) for b in candidates),
                    median_ready_wait_s=statistics.median(sum(b["prefetch"]["ready_wait_s"]) for b in candidates),
                    median_steady_ready_wait_s=statistics.median(sum(b["prefetch"]["ready_wait_s"][1:]) for b in candidates),
                    median_copied_gib=statistics.median(sum(b["prefetch"]["copied_gib"]) for b in candidates),
                )
            rows[name(cap)] = entry
        # Compare against the fastest complete exact-count configuration,
        # not just the reference (which is R0 at 289 frames). Descriptive
        # timing tolerances are not a runtime policy or VRAM limit.
        complete = [cap for cap in caps if rows[name(cap)]["accepted_pairs"] == len(profile.ANCHORS) and rows[name(cap)]["all_exact_counts"]]
        fastest = min(complete, key=lambda cap: rows[name(cap)]["median_dit_s"]) if complete else None
        eligible = []
        if fastest is not None:
            for cap in complete:
                ratios = [g[name(cap)]["timings_s"]["Run DiT"][0] / g[name(fastest)]["timings_s"]["Run DiT"][0] for g in groups]
                rows[name(cap)]["median_dit_ratio_to_fastest"] = statistics.median(ratios)
                rows[name(cap)]["worst_dit_ratio_to_fastest"] = max(ratios)
                if statistics.median(ratios) <= 1.01 and max(ratios) <= 1.03:
                    eligible.append(cap)
        report[str(frames)] = {
            "reference": ref_name,
            "configs": rows,
            "fastest_complete_cap": fastest,
            "lowest_near_fastest_cap": min(eligible) if eligible else None,
        }
    return report


def save(out, summary):
    summary["comparison_by_frames"] = summarize(summary["results"])
    sweep.write_json(out / "summary.json", summary)
    sections = [
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Phase 63 residency efficiency</title>',
        "<style>body{font:16px system-ui;background:#14171b;color:#eee;margin:20px}a{color:#8fc5ff}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}article{padding:12px;border-radius:8px;background:#22272d}video{width:100%;display:block}small{display:block}</style>",
        '<h1>Phase 63 — FP16 residency efficiency</h1><p><a href="summary.json">Benchmark metrics</a></p>',
    ]
    for key, group in summary["results"].items():
        sections.append(f"<h2>{html.escape(key)}</h2><div class=grid>")
        for label, row in group.items():
            sections.append(f"<article><h3>{html.escape(label)}</h3>")
            if row.get("video_completed"):
                uri = f"{key}/{label}/candidate.mp4"
                sections.append(f'<video controls playsinline preload="metadata" src="{uri}"></video><a href="{uri}">MP4</a>')
                times = row["timings_s"]
                sections.append(f"<small>Actual R{row['resident_blocks']} · DiT {times['Run DiT'][0]:.2f}s · Total {times['Total Cost'][0]:.2f}s · peak {row['driver_peak_used_mib']} MiB</small>")
            if row.get("reused_from"):
                sections.append("<small>Reused Phase 62 control</small>")
            sections.append(f"<small>{'Exact / accepted' if row.get('accepted') else html.escape(row.get('error', 'Not accepted'))}</small></article>")
        sections.append("</div>")
    (out / "index.html").write_text("\n".join(sections))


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
    if not previous["complete"] or previous["commit"] != PHASE62_COMMIT or previous["lengths"] != [97, 193]:
        raise RuntimeError("Expected complete revised Phase 62")
    gpu = sweep.checked_gpu(previous["gpu"]["uuid"])
    affinity = sorted(os.sched_getaffinity(0))
    if affinity != previous["cpu_affinity"]:
        raise RuntimeError("CPU affinity differs")
    hashes = profile.validate_libraries(previous["libraries"])
    preset = profile.read_json(bench.ROOT / "configs/lingbot_video/lingbot_video_v100_phase58.json")
    auto_preset = profile.read_json(bench.ROOT / "configs/lingbot_video/lingbot_video_v100_phase62_auto.json")
    if auto_preset != dict(preset, lingbot_reference_auto_residency=True):
        raise RuntimeError("Unexpected automatic preset")
    requests, anchors, reused = {}, {}, {}
    for prompt, (digest, request_hash, tokens) in profile.ANCHORS.items():
        key97 = f"{prompt}-97"
        request = profile.read_json(args.previous / key97 / "fixed" / "request.json")
        if profile.request_digest(request) != request_hash:
            raise RuntimeError(f"{prompt}: unexpected original request")
        requests[prompt] = request
        for frames, fixed_count in auto.LENGTHS.items():
            key = f"{prompt}-{frames}"
            ref, candidate = (previous["results"][key][kind] for kind in ("fixed", "auto"))
            req = dict(request, num_frames=frames)
            validate_source(args.previous, key, "fixed", dict(preset, lingbot_reference_resident_blocks=fixed_count), req, frames, ref)
            folder = validate_source(args.previous, key, "auto", auto_preset, req, frames, candidate)
            if (
                ref["decoded_sha256"] != candidate["decoded_sha256"]
                or ref["coverage"]["tokens"] != candidate["coverage"]["tokens"]
                or candidate["retries"]
                or (frames == 97 and (ref["decoded_sha256"] != digest or ref["coverage"]["tokens"] != tokens or candidate["resident_blocks"] != 18))
            ):
                raise RuntimeError(f"{key}: previous Phase 62 pair not eligible")
            anchors[key] = ref
            if frames == 97:
                reused[key] = (folder, candidate)
    out = bench.ROOT / "reference-results" / f"performance-phase63-residency-efficiency-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    summary = {
        "complete": False,
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "source_phase62": str(args.previous.resolve()),
        "source_phase62_commit": PHASE62_COMMIT,
        "gpu": gpu,
        "libraries": hashes,
        "cpu_affinity": affinity,
        "caps": CAPS,
        "results": {},
    }
    try:
        total = len(requests) * sum(map(len, CAPS.values()))
        i = 0
        for frames, caps in CAPS.items():
            for index, (prompt, original) in enumerate(requests.items()):
                key = f"{prompt}-{frames}"
                group = summary["results"][key] = {}
                request = dict(original, num_frames=frames)
                ref = anchors.get(key)
                # Control first; rotate remaining caps to reduce ordering bias.
                others = caps[1:]
                shift = index % len(others)
                for cap in caps[:1] + others[shift:] + others[:shift]:
                    i += 1
                    label = name(cap)
                    work = out / key / label
                    config = dict(auto_preset, lingbot_reference_resident_blocks=cap)
                    print(f"[{i}/{total}] {key}: {label}", flush=True)
                    if frames == 97 and cap == 18:
                        folder, row = reused[key]
                        shutil.copytree(folder, work)
                        row = dict(row, configuration=label, reused_from=str(folder.resolve()))
                        print("  Reused verified Phase 62 automatic R18", flush=True)
                    else:
                        row = sweep.run_one(work, config, request, label, gpu, ref, expected_frames=frames, timeout_s=LONG_TIMEOUT if frames == 289 else 480)
                    row["video_completed"] = (work / "candidate.mp4").is_file() and "decoded_sha256" in row
                    if row["accepted"]:
                        try:
                            validate_auto(work, row, cap)
                        except RuntimeError as error:
                            row["accepted"] = False
                            row["error"] = str(error)
                    group[label] = row
                    sweep.write_json(work / "summary.json", row)
                    save(out, summary)
                    if not row["accepted"]:
                        if cap == caps[0]:
                            raise RuntimeError(f"{key}: reference failed: {row.get('error')}")
                        print(f"  Rejected: {row.get('error')}", flush=True)
                        continue
                    if ref is None:
                        ref = row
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
