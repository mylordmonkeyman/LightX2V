"""Phase 52: integrated 97-frame A/B of successful concurrent expert pilots."""

import argparse
import html
import os
import re
import signal
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

import benchmark_v100_attention_review as review
import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_residency as bench

PHASE51_COMMIT = "c3b63c72a350cb21622b0f4c085c5dc9660eb4e1"
CONFIGURATIONS = {sweep.CONTROL: 1, "streams-2": 2, "streams-4": 4}


def schedule(prompts, configurations=CONFIGURATIONS):
    names = list(configurations)
    for i, prompt in enumerate(prompts):
        shift = i % len(names)
        for name in names[shift:] + names[:shift]:
            yield prompt, name


def validate_previous(previous, references):
    if not previous["complete"] or previous["commit"] != PHASE51_COMMIT or previous["frames"] != 97:
        raise RuntimeError("Expected completed Phase 51 replay")
    for prompt, (_, _, control) in references.items():
        item = previous["results"][prompt]
        replay = item["replay"]
        if item["control_decoded_sha256"] != control["decoded_sha256"] or replay["tokens"] != control["coverage"]["tokens"]:
            raise RuntimeError(f"{prompt}: mismatched replay provenance")
        base = replay["results"]["production"]
        for name in CONFIGURATIONS:
            if name == sweep.CONTROL:
                name = "production"
            candidate = replay["results"][name]
            if not (candidate["exact"] and candidate["repeat_exact"] and candidate["finite"] and candidate["timed_exact"] == [True] * 9 and candidate["timed_finite"] == [True] * 9):
                raise RuntimeError(f"{prompt}: {name} replay was not exact")
            if name != "production" and candidate["median_ms"] >= base["median_ms"]:
                raise RuntimeError(f"{prompt}: {name} was not faster")


def coverage(log, streams):
    rows = [(int(a), int(b)) for a, b in re.findall(r"LingBot concurrent experts: streams=(\d+), cumulative calls=(\d+)", log)]
    expected = [] if streams == 1 else [(streams, n) for n in (48, 96, 144, 192)]
    if rows != expected:
        raise RuntimeError(f"Incorrect concurrent-expert coverage: {rows}, expected {expected}")
    return rows


def aggregate(results, configurations=CONFIGURATIONS, control_name=sweep.CONTROL):
    overview = {}
    for name in configurations:
        pairs = [
            (group[control_name], group[name])
            for group in results.values()
            if all(key in group and group[key].get("video_completed") and "Run DiT" in group[key].get("timings_s", {}) for key in (control_name, name))
        ]
        entry = {
            "completed_pairs": len(pairs),
            "exact_accepted_pairs": sum(a["accepted"] and b["accepted"] for a, b in pairs),
        }
        if pairs:
            for label in ("Total Cost", "Run DiT"):
                ratios = [a["timings_s"][label][0] / b["timings_s"][label][0] for a, b in pairs]
                entry[label] = {"paired_speedups": ratios, "median_paired_speedup": statistics.median(ratios)}
            ratios = [a["coverage"]["ffn_s"] / b["coverage"]["ffn_s"] for a, b in pairs]
            entry["ffn"] = {"paired_speedups": ratios, "median_paired_speedup": statistics.median(ratios)}
            entry["peak_driver_mib"] = max(b["driver_peak_used_mib"] for _, b in pairs)
        overview[name] = entry
    return overview


def save(out, summary, configurations=CONFIGURATIONS, control_name=sweep.CONTROL, title="Phase 52 — concurrent experts"):
    summary["comparison"] = aggregate(summary["results"], configurations, control_name)
    sweep.write_json(out / "summary.json", summary)
    sections = [
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Concurrent MoE comparison</title>',
        "<style>body{font:16px system-ui;background:#14171b;color:#eee;margin:20px}a{color:#8fc5ff}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}article{padding:12px;border-radius:8px;background:#22272d}video{width:100%;display:block}small{display:block}</style>",
        f'<h1>{html.escape(title)}</h1><p><a href="summary.json">Benchmark metrics</a></p>',
    ]
    for prompt, group in summary["results"].items():
        sections.append(f"<h2>{html.escape(prompt.title())}</h2><div class=grid>")
        for name in configurations:
            if name not in group:
                continue
            r = group[name]
            sections.append(f"<article><h3>{html.escape(name)}</h3>")
            if r.get("video_completed"):
                uri = f"{prompt}/{name}/candidate.mp4"
                sections.append(f'<video controls playsinline preload="metadata" src="{uri}"></video><a href="{uri}">MP4</a>')
            if "Run DiT" in r.get("timings_s", {}):
                dit, total = (r["timings_s"][label][0] for label in ("Run DiT", "Total Cost"))
                sections.append(f"<small>DiT {dit:.2f}s · Total {total:.2f}s · peak {r['driver_peak_used_mib']} MiB</small>")
            if r.get("decoded_metrics"):
                m = r["decoded_metrics"]
                sections.append(f"<small>RGB RMSE {m['rmse_rgb_0_255']:.4f} · identical frames {m['identical_frames']}/97</small>")
            if r.get("error"):
                sections.append(f"<small>{html.escape(r['error'])}</small>")
            sections.append("</article>")
        sections.append("</div>")
    (out / "index.html").write_text("\n".join(sections))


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
        raise RuntimeError("Phase 51 native library identity changed")
    references = {prompt: profile.validate_reference(args.control, historical, prompt) for prompt in profile.ANCHORS}
    validate_previous(previous, references)
    out = bench.ROOT / "reference-results" / f"performance-phase52-long-r18-moe-streams-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    results = {prompt: {} for prompt in references}
    summary = {
        "complete": False,
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "frames": 97,
        "gpu": gpu,
        "libraries": hashes,
        "configurations": CONFIGURATIONS,
        "source_replay": str(args.previous.resolve()),
        "source_control": str(args.control.resolve()),
        "results": results,
    }
    try:
        for i, (prompt, name) in enumerate(schedule(references), 1):
            config, request, control = references[prompt]
            streams = CONFIGURATIONS[name]
            if streams != 1:
                config = dict(config, lingbot_v100_moe_expert_streams=streams)
            work = out / prompt / name
            print(f"[{i}/9] {prompt}: {name}", flush=True)
            r = sweep.run_one(work, config, request, name, gpu, control)
            results[prompt][name] = r
            candidate = work / "candidate.mp4"
            r["video_completed"] = candidate.is_file() and "decoded_sha256" in r
            if r["video_completed"]:
                try:
                    r["stream_coverage"] = coverage((work / "combined.log").read_text(), streams)
                except RuntimeError as error:
                    r["accepted"] = False
                    r["error"] = str(error)
                r["decoded_metrics"] = review.decoded_metrics(args.control / prompt / sweep.CONTROL / "candidate.mp4", candidate)
            sweep.write_json(work / "summary.json", r)
            save(out, summary)
            if name == sweep.CONTROL and not r["accepted"]:
                raise RuntimeError(f"{prompt}: fresh production control failed")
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
