"""Review finite attention pilots and compare matched long videos."""

import argparse
import ctypes
import html
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import benchmark_v100_attention_counters as counters
import benchmark_v100_attention_diagnostics as diagnostics
import benchmark_v100_attention_occupancy as pilot
import benchmark_v100_attention_wide as wide
import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_residency as bench

NAMES = (pilot.BASELINE, *pilot.VARIANTS)
DIRECT_NAMES = (pilot.BASELINE, diagnostics.DIRECT)
ENTRY = "scripts.lingbot_video.phase47_video_entry"


def timing_order(names, index):
    offset = index % len(names)
    return names[offset:] + names[:offset]


def replay(capture, tokens, libraries):
    import torch

    names = tuple(libraries)
    if names not in (NAMES, DIRECT_NAMES) and not (len(names) >= 2 and names[0] == pilot.BASELINE and set(names) <= set(wide.NAMES)):
        raise RuntimeError("Unexpected review library list or order")
    with torch.inference_mode():
        if torch.cuda.get_device_capability() != (7, 0):
            raise RuntimeError("Replay requires SM70")
        data = torch.load(capture, map_location="cpu", weights_only=True)
        inputs = tuple(data[key].to("cuda").unsqueeze(0).transpose(1, 2).contiguous() for key in ("q", "k", "v"))
        reference = data["reference"].to("cuda").reshape(1, tokens, 16, 128).contiguous()
        del data
        if any(t.shape != (1, 16, tokens, 128) or t.dtype != torch.float16 for t in inputs) or reference.dtype != torch.float16:
            raise RuntimeError("Unexpected capture geometry")
        output = torch.empty_like(reference)
        stream = torch.cuda.current_stream().cuda_stream
        funcs, records = {}, {}
        for name in names:
            lib = ctypes.CDLL(libraries[name])
            fn = lib.lingbot_onecat_forward
            fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
            fn.restype = ctypes.c_int
            funcs[name] = (lib, fn)

        def invoke(name):
            rc = funcs[name][1](*(x.data_ptr() for x in inputs), output.data_ptr(), 1, tokens, 16, 128, torch.cuda.current_device(), stream)
            if rc:
                raise RuntimeError(f"{name} CUDA launch failure: {rc}")

        for name in names:
            output.fill_(float("nan"))
            invoke(name)
            torch.cuda.synchronize()
            result = diagnostics.differences(output, reference)
            result["bit_mismatch_fraction"] = result["bit_mismatches"] / result["elements"]
            first = output.clone()
            output.fill_(float("nan"))
            invoke(name)
            torch.cuda.synchronize()
            result["repeat_bit_exact"] = bool(torch.equal(first.view(torch.int16), output.view(torch.int16)))
            result["repeat_nonfinite"] = int((~torch.isfinite(output)).sum())
            del first
            result["kernel_ms"] = []
            records[name] = result
        control = records[pilot.BASELINE]
        if not (control["exact"] and control["repeat_bit_exact"]):
            raise RuntimeError("Production capture control not exact")
        # Finite, non-bit-exact candidates are intentionally eligible.
        valid = [name for name in names if records[name]["nonfinite"] == records[name]["repeat_nonfinite"] == 0]
        for name in valid:
            for _ in range(2):
                invoke(name)
        torch.cuda.synchronize()
        for i in range(pilot.REPEATS):
            for name in timing_order(valid, i):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                invoke(name)
                end.record()
                end.synchronize()
                records[name]["kernel_ms"].append(start.elapsed_time(end))
        for name in valid:
            output.fill_(float("nan"))
            invoke(name)
            torch.cuda.synchronize()
            result = records[name]
            result["final_nonfinite"] = int((~torch.isfinite(output)).sum())
            result["final_exact"] = bool(torch.equal(output.view(torch.int16), reference.view(torch.int16)))
            if result["final_nonfinite"]:
                result["timing_valid"] = False
            else:
                result["timing_valid"] = True
                result["median_ms"] = statistics.median(result["kernel_ms"])
                result["speedup"] = statistics.median(a / b for a, b in zip(control["kernel_ms"], result["kernel_ms"]))
        if not control.get("final_exact"):
            raise RuntimeError("Production control changed after timing")
        print("Phase 47 review replay: " + json.dumps({"tokens": tokens, "variants": records}, allow_nan=False), flush=True)


def frame_stats(a, b):
    """RGB24 channel-level and pixel-level errors; accumulate without overflow."""
    import numpy as np

    d = a.astype(np.int16) - b.astype(np.int16)
    absolute = np.abs(d)
    return {
        "abs_sum": int(absolute.sum(dtype=np.int64)),
        "square_sum": int(np.square(d.astype(np.int32)).sum(dtype=np.int64)),
        "changed_channels": int(np.count_nonzero(d)),
        "changed_pixels": int(np.count_nonzero(np.any(d != 0, axis=-1))),
        "max_abs": int(absolute.max()),
    }


def decoded_metrics(control, candidate):
    import numpy as np

    width, height, frames = 832, 480, sweep.FRAMES
    size = width * height * 3
    processes = []
    frame_rows = []
    try:
        for path in (control, candidate):
            processes.append(
                subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "1", "-i", str(path), "-map", "0:v:0", "-pix_fmt", "rgb24", "-threads", "1", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
            )
        for index in range(frames):
            data = [p.stdout.read(size) for p in processes]
            if any(len(x) != size for x in data):
                raise RuntimeError(f"Unexpected decoded frame length at {index}")
            a, b = (np.frombuffer(x, dtype=np.uint8).reshape(height, width, 3) for x in data)
            frame_rows.append({"frame": index, **frame_stats(a, b)})
        for proc in processes:
            if proc.stdout.read(1) or proc.wait(timeout=30):
                raise RuntimeError("Unexpected extra decoded frames or decoding failure")
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
    total = frames * size
    mse = sum(row["square_sum"] for row in frame_rows) / total
    return {
        "mae_rgb_0_255": sum(row["abs_sum"] for row in frame_rows) / total,
        "rmse_rgb_0_255": math.sqrt(mse),
        "psnr_db": 10 * math.log10(255**2 / mse) if mse else None,
        "max_abs_rgb": max(row["max_abs"] for row in frame_rows),
        "changed_channel_fraction": sum(row["changed_channels"] for row in frame_rows) / total,
        "changed_pixel_fraction": sum(row["changed_pixels"] for row in frame_rows) / (total / 3),
        "identical_frames": sum(row["changed_channels"] == 0 for row in frame_rows),
        "frames": frame_rows,
    }


def verify_libraries(previous_dir, previous, hashes):
    paths = profile.read_json(previous_dir / "libraries.json")
    if set(paths) != set(NAMES):
        raise RuntimeError("Expected exactly the four original Phase 47 binaries")
    expected = {pilot.BASELINE: hashes["onecat_library_sha256"]}
    expected.update({name: previous["builds"][name]["library_sha256"] for name in pilot.VARIANTS})
    for name, path in paths.items():
        if counters.sha256_file(Path(path)) != expected[name]:
            raise RuntimeError(f"Phase 47 library identity mismatch: {name}")
    return {name: paths[name] for name in NAMES}, expected


def verify_direct(previous_dir, previous, hashes):
    paths = profile.read_json(previous_dir / "libraries.json")
    record = previous["builds"][diagnostics.DIRECT]
    if not record["built"] or paths[diagnostics.DIRECT] != record["path"]:
        raise RuntimeError("Phase 48 direct library identity mismatch")
    expected = {pilot.BASELINE: hashes["onecat_library_sha256"], diagnostics.DIRECT: record["sha256"]}
    selected = {name: paths[name] for name in DIRECT_NAMES}
    for name, path in selected.items():
        if counters.sha256_file(Path(path)) != expected[name]:
            raise RuntimeError(f"Phase 48 library identity mismatch: {name}")
    return selected, expected


def candidate_video_gate(replays, name):
    """Advance a finite, repeatable candidate only if all three are faster."""
    if set(replays) != set(profile.ANCHORS):
        return False
    return all(r["variants"][name].get("timing_valid") and r["variants"][name].get("repeat_bit_exact") and r["variants"][name].get("speedup", 0) > 1.0 for r in replays.values())


def direct_video_gate(replays):
    return candidate_video_gate(replays, diagnostics.DIRECT)


def comparable(result):
    return bool(result.get("video_completed") and result.get("timings_s"))


def aggregate(summary):
    overview = {}
    for name in summary.get("configurations", NAMES):
        pairs = [(p[pilot.BASELINE], p[name]) for p in summary["videos"].values() if pilot.BASELINE in p and name in p and comparable(p[pilot.BASELINE]) and comparable(p[name])]
        entry = {"completed_videos": len(pairs), "exact_videos": sum(b.get("matches_control", False) for _, b in pairs)}
        if pairs:
            for label in ("Total Cost", "Run DiT"):
                values = [b["timings_s"][label][0] for _, b in pairs]
                ratios = [a["timings_s"][label][0] / b["timings_s"][label][0] for a, b in pairs]
                entry[label] = {"median_s": statistics.median(values), "median_paired_speedup": statistics.median(ratios), "paired_speedups": ratios}
        timings = [p["variants"][name]["speedup"] for p in summary["replays"].values() if p["variants"][name].get("timing_valid")]
        if timings:
            entry["kernel_median_paired_speedup"] = statistics.median(timings)
        overview[name] = entry
    return overview


def write_index(out, summary):
    sections = [
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Attention kernel video review</title><style>body{font:16px system-ui;background:#14171b;color:#eee;margin:20px}a{color:#8fc5ff}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:16px}article{background:#22272d;padding:12px;border-radius:8px}video{width:100%;display:block}h3{margin-top:0}small{display:block;margin-top:8px}</style><h1>Attention kernel — 97-frame video comparison</h1><p><a href="summary.json">Full benchmark metrics (JSON)</a></p>'
    ]
    if "video_decision" in summary:
        sections.append(f"<p>{html.escape(summary['video_decision'])}</p>")
    for prompt, replay_record in summary["replays"].items():
        sections.append(
            f"<p>{html.escape(prompt)}: " + " · ".join(f"{html.escape(name)} {record['median_ms']:.2f} ms" for name, record in replay_record["variants"].items() if record.get("timing_valid")) + "</p>"
        )
    for prompt, results in summary["videos"].items():
        sections.append(f"<h2>{html.escape(prompt.title())}</h2><div class=grid>")
        for name in summary.get("configurations", NAMES):
            result = results.get(name)
            if result is None:
                continue
            sections.append(f"<article><h3>{html.escape(name)}</h3>")
            if (out / prompt / name / "candidate.mp4").is_file():
                uri = f"{prompt}/{name}/candidate.mp4"
                sections.append(f'<video controls playsinline preload="metadata" src="{uri}"></video><a href="{uri}">MP4</a>')
            if comparable(result):
                dit = result["timings_s"]["Run DiT"][0]
                total = result["timings_s"]["Total Cost"][0]
                metric = result.get("decoded_metrics", {})
                psnr = metric.get("psnr_db")
                psnr_display = f"{psnr:.2f} dB" if psnr is not None else "identical" if metric else "unavailable"
                sections.append(f"<small>DiT {dit:.2f}s · Total {total:.2f}s · PSNR {psnr_display}</small>")
            elif result.get("error"):
                sections.append(f"<small>{html.escape(result['error'])}</small>")
            sections.append("</article>")
        sections.append("</div>")
    (out / "index.html").write_text("\n".join(sections))


def save(out, summary):
    summary["comparison"] = aggregate(summary)
    sweep.write_json(out / "summary.json", summary)
    write_index(out, summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--phase48-direct", action="store_true", help="Review only production and the Phase 48 direct-staging binary")
    mode.add_argument("--phase49-wide", action="store_true", help="Build and review 128-query, 512-thread pilots")
    p.add_argument("--force-videos", action="store_true", help="Render finite candidates even if the Phase 48 direct kernel is slower")
    p.add_argument("--capture-source", type=Path)
    p.add_argument("--control", type=Path)
    p.add_argument("--replay", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--tokens", type=int, help=argparse.SUPPRESS)
    p.add_argument("--libraries", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.replay:
        replay(args.replay, args.tokens, profile.read_json(args.libraries))
        return
    if not all((args.previous, args.capture_source, args.control)):
        p.error("--previous, --capture-source and --control are required")
    signal.signal(signal.SIGTERM, bench.interrupted)
    prior = profile.read_json(args.previous / "summary.json")
    phase44 = profile.read_json(args.control / "summary.json")
    if args.force_videos and not (args.phase48_direct or args.phase49_wide):
        p.error("--force-videos requires a gated review")
    if not prior["complete"] or prior["frames"] != sweep.FRAMES:
        raise RuntimeError("Completed original benchmark required")
    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(bench.ROOT), CUDA_HOME="/usr/local/cuda-12.9", PROFILING_DEBUG_LEVEL="2")
    os.environ.pop("LINGBOT_EXTERNAL_ATTENTION_ADAPTER", None)
    if any(key in os.environ for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise RuntimeError("Unset OMP_NUM_THREADS and MKL_NUM_THREADS")
    gpu = sweep.checked_gpu(prior["gpu"]["uuid"])
    if sorted(os.sched_getaffinity(0)) != phase44["cpu_affinity"]:
        raise RuntimeError("CPU affinity changed since Phase 44")
    hashes = profile.validate_libraries(prior["native_libraries"] if args.phase49_wide else prior["libraries"])
    if hashes != profile.validate_libraries(phase44["libraries"]):
        raise RuntimeError("Phase 44/47 library provenance mismatch")
    captures = counters.reuse_entries(args.capture_source, profile.ANCHORS)
    if captures != prior["captures"]:
        raise RuntimeError("Phase 47 capture provenance mismatch")
    names = wide.NAMES if args.phase49_wide else DIRECT_NAMES if args.phase48_direct else NAMES
    if args.phase49_wide:
        if prior.get("review") != "phase48-direct-review":
            raise RuntimeError("Phase 49 requires the completed Phase 48 performance review")
        baseline_path = pilot.VENDOR / "build/libonecat_dense.so"
        paths = {pilot.BASELINE: str(baseline_path)}
        library_hashes = {pilot.BASELINE: hashes["onecat_library_sha256"]}
        if counters.sha256_file(baseline_path) != library_hashes[pilot.BASELINE]:
            raise RuntimeError("Phase 49 control library identity mismatch")
    else:
        verify = verify_direct if args.phase48_direct else verify_libraries
        paths, library_hashes = verify(args.previous, prior, hashes)
    references = {prompt: profile.validate_reference(args.control, phase44, prompt) for prompt in profile.ANCHORS}
    tag = "phase49-wide-review" if args.phase49_wide else "phase48-direct-review" if args.phase48_direct else "phase47-redo-long-videos"
    out = bench.ROOT / "reference-results" / f"performance-{tag}-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    summary = {
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "frames": sweep.FRAMES,
        "fps": 24,
        "gpu": gpu,
        "native_libraries": hashes,
        "attention_libraries": library_hashes,
        "captures": captures,
        "source_commit": prior["commit"],
        "configurations": names,
        "review": tag,
        "replays": {},
        "videos": {prompt: {} for prompt in references},
        "complete": False,
    }
    summary["phase48_commit" if args.phase48_direct or args.phase49_wide else "phase47_commit"] = prior["commit"]
    sweep.write_json(out / "libraries.json", paths)
    save(out, summary)
    try:
        if args.phase49_wide:
            print("Building Phase 49 512-thread pilots", flush=True)
            builds = wide.build(out)
            summary["builds"] = builds
            for name, record in builds.items():
                if record["built"]:
                    paths[name] = record["path"]
                    library_hashes[name] = record["sha256"]
            names = tuple(paths)
            summary["configurations"] = names
            sweep.write_json(out / "libraries.json", paths)
            save(out, summary)
            if len(names) == 1:
                raise RuntimeError("No wide candidate compiled")
        for prompt, capture in captures.items():
            work = out / "replay" / prompt
            work.mkdir(parents=True)
            cli = [sys.executable, str(Path(__file__).resolve()), "--replay", capture["path"], "--tokens", str(capture["tokens"]), "--libraries", str(out / "libraries.json")]
            log = work / "replay.log"
            print(f"{tag} replay: {prompt}", flush=True)
            bench.supervised_run(cli, log, work / "telemetry.jsonl", sweep.checked_gpu(gpu["uuid"]))
            rows = re.findall(r"Phase 47 review replay: (.+)", log.read_text())
            if len(rows) != 1:
                raise RuntimeError("Missing unique replay result")
            result = json.loads(rows[0])
            if result["tokens"] != capture["tokens"] or set(result["variants"]) != set(names):
                raise RuntimeError("Replay provenance mismatch")
            summary["replays"][prompt] = result
            save(out, summary)
        video_names = names
        if args.phase49_wide:
            winners = [name for name in names[1:] if candidate_video_gate(summary["replays"], name)]
            video_names = names if args.force_videos else (pilot.BASELINE, *winners)
            summary["video_decision"] = "Candidates faster on all three prompts: " + (", ".join(winners) or "none")
            if args.force_videos:
                summary["video_decision"] += ". Video generation explicitly requested."
            save(out, summary)
            if len(video_names) == 1:
                summary["complete"] = True
                return
        if args.phase48_direct:
            advance = direct_video_gate(summary["replays"])
            summary["video_decision"] = (
                "Direct-staging kernel faster on all three prompts; generating matched videos."
                if advance
                else "Direct-staging kernel did not demonstrate a repeatable speed advantage on all three prompts."
            )
            if args.force_videos and not advance:
                summary["video_decision"] += " Video generation explicitly requested despite this."
            save(out, summary)
            if not (advance or args.force_videos):
                summary["complete"] = True
                return
        for i, (prompt, (config, request, historical)) in enumerate(references.items()):
            # Fresh matched control first; rotate candidates between prompts.
            variants = [pilot.BASELINE, *timing_order(list(video_names[1:]), i)]
            for name in variants:
                print(f"{tag} video: {prompt}/{name}", flush=True)
                result_path = out / prompt / name
                records = summary["videos"][prompt]
                if not summary["replays"][prompt]["variants"][name].get("timing_valid"):
                    records[name] = {"video_completed": False, "error": "Nonfinite replay; video skipped"}
                    save(out, summary)
                    continue
                os.environ.update(LINGBOT_PHASE47_LIBRARY=paths[name], LINGBOT_PHASE47_LIBRARY_SHA256=library_hashes[name])
                try:
                    result = sweep.run_one(result_path, config, request, sweep.CONTROL if name == pilot.BASELINE else name, gpu, records.get(pilot.BASELINE), inference_module=ENTRY)
                finally:
                    os.environ.pop("LINGBOT_PHASE47_LIBRARY", None)
                    os.environ.pop("LINGBOT_PHASE47_LIBRARY_SHA256", None)
                result["configuration"] = name
                result["library_sha256"] = library_hashes[name]
                if f"Phase 47 video library: {library_hashes[name]}" not in (result_path / "combined.log").read_text():
                    raise RuntimeError(f"Candidate library not confirmed: {name}")
                result["video_completed"] = bool(
                    result.get("decoded_sha256")
                    and (result_path / "candidate.mp4").is_file()
                    and (result.get("accepted") or result.get("error") == "Decoded RGB24 mismatch against matched Phase 43 control")
                )
                records[name] = result
                if name == pilot.BASELINE:
                    result["matches_control"] = result.get("decoded_sha256") == historical["decoded_sha256"]
                    if not result["video_completed"] or not result["matches_control"]:
                        raise RuntimeError(f"Fresh production video drifted from Phase 44: {prompt}")
                save(out, summary)
                if result["video_completed"]:
                    result["decoded_metrics"] = decoded_metrics(out / prompt / pilot.BASELINE / "candidate.mp4", result_path / "candidate.mp4")
                sweep.write_json(result_path / "summary.json", result)
                save(out, summary)
        summary["complete"] = True
    finally:
        save(out, summary)
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
