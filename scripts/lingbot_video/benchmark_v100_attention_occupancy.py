"""Phase 47: isolate exact-arithmetic register/shared-memory occupancy pilots on saved long captures."""

import argparse
import ctypes
import difflib
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import benchmark_v100_attention_counters as counters
import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_residency as bench

VENDOR = bench.ROOT / "third_party/onecatrt"
SOURCE = VENDOR / "csrc/sm70/kernels/vision/dense_flash_attn.cu"
SOURCE_SHA = "d1a9ae4a2c3503681472c6d2d8dcd67ecf4fdbf9663831617742b63731940736"
BASELINE = "regp128"
VARIANTS = {"bm64-separate": (False, 1), "bm64-alias": (True, 1), "bm64-alias-lb2": (True, 2)}
REPEATS = 7


def replace_exact(text, old, new, count=1):
    if text.count(old) != count:
        raise RuntimeError(f"Unexpected vendor source pattern: {old[:80]!r}")
    return text.replace(old, new)


def generate(source, alias, min_blocks):
    """Only derive the register-P kernel; leave the vendored original untouched."""
    if hashlib.sha256(source.encode()).hexdigest() != SOURCE_SHA:
        raise RuntimeError("Unexpected vendored source identity")
    start = source.index("template <int kHeadDim>\nstruct FlashRegPSmem")
    end = source.index("template <int kHeadDim, bool kCausal>\nOnecatStatus launch_impl", start)
    original = source[start:end]
    x = original
    x = replace_exact(x, "__half Q[128][kHeadDim]", "__half Q[64][kHeadDim]")
    x = replace_exact(x, "__launch_bounds__(256, 1)", f"__launch_bounds__(256, {min_blocks})")
    x = replace_exact(x, "constexpr int32_t kBM = 128;", "constexpr int32_t kBM = 64;")
    x = replace_exact(x, "  extern __shared__", "  constexpr int32_t kQPasses = kBM / kRowsPerPass;\n\n  extern __shared__")
    # Only Q input/output have half the rows; K and V still load 128 keys.
    loop = "for (int32_t p = 0; p < kPasses; ++p)"
    first, last = x.index(loop), x.rindex(loop)
    x = x[:last] + x[last:].replace(loop, loop.replace("kPasses", "kQPasses"), 1)
    x = x[:first] + x[first:].replace(loop, loop.replace("kPasses", "kQPasses"), 1)
    x = replace_exact(x, "warp * 16", "warp * 8", 2)
    x = replace_exact(x, "DenseOAccum<kHeadDim> o0, o1;", "DenseOAccum<kHeadDim> o0;")
    x = replace_exact(x, "Mma8x32 s00, s01, s02, s03, s10, s11, s12, s13;", "Mma8x32 s00, s01, s02, s03;", 2)
    x = replace_exact(x, "PRegTile p0[4], p1[4];", "PRegTile p0[4];", 2)
    x = replace_exact(x, "run_pv = [&](const PRegTile p0[4], const PRegTile p1[4])", "run_pv = [&](const PRegTile p0[4])")
    x = replace_exact(x, "run_pv(p0, p1)", "run_pv(p0)", 2)
    x = replace_exact(x, "s03, s10, s11, s12, s13)", "s03)", 2)
    x, n = re.subn(r",\n\s*Mma8x32& s10, Mma8x32& s11, Mma8x32& s12,\s*Mma8x32& s13\)", ")", x)
    if n != 2:
        raise RuntimeError("Unexpected QK lambda signatures")
    x, n = re.subn(r"(?m)^\s*const uint4 qa1 =\n[^\n]*;\n", "", x)
    if n != 2:
        raise RuntimeError("Unexpected second-group Q loads")
    x, n = re.subn(r"(?m)^  o1\.store_half_smem[^\n]*\n[^\n]*\n[^\n]*\n", "", x)
    if n != 1:
        raise RuntimeError("Unexpected second-group epilogue")
    # Eliminate exclusively second-query-group statements, preserving each
    # remaining query's dot product, key tiling, and online softmax ordering.
    lines = x.splitlines()
    x = "\n".join(line for line in lines if not re.search(r"\b(?:s1[0-3]|o1|m_e1|m_o1|l_e1|l_o1|q1m|pa1[xyzw]|p1)\b", line)) + "\n"
    if re.search(r"\b(?:s1[0-3]|o1|m_e1|m_o1|l_e1|l_o1|q1m|pa1[xyzw]|p1|qa1)\b", x):
        raise RuntimeError("Second query group remains")
    x = replace_exact(x, "(seq + 127) / 128", "(seq + 63) / 64")
    if alias:
        # K and V do not overlap in lifetime, but other warps might still
        # be reading the old tile. Add explicit barriers before overwrites.
        x = replace_exact(x, "  alignas(16) __half V[128][kHeadDim];\n", "")
        x = x.replace("sm.V[", "sm.K[")
        x = replace_exact(x, "    st_v(vr);", "    __syncthreads();  // All warps finished reading K.\n    st_v(vr);", 2)
        x = replace_exact(x, "    run_pv(p0);\n    if (next_kv < seq)", "    run_pv(p0);\n    __syncthreads();  // All warps finished reading V.\n    if (next_kv < seq)")
    return source[:start] + x + source[end:]


def build_variants(out, build_dir):
    source = SOURCE.read_text()
    nvcc = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda-12.9")) / "bin/nvcc"
    if not nvcc.is_file():
        raise RuntimeError(f"nvcc not found: {nvcc}")
    paths = {BASELINE: str(VENDOR / "build/libonecat_dense.so")}
    records = {}
    for name, (alias, blocks) in VARIANTS.items():
        sub = build_dir / name
        sub.mkdir()
        derived = generate(source, alias, blocks)
        # Retain upstream license and notices in the derived source;
        # the original bridge includes a relative source path.
        path = sub / "dense_flash_attn.cu"
        path.write_text(derived)
        bridge = (VENDOR / "bridge.cu").read_text().replace("csrc/sm70/kernels/vision/dense_flash_attn.cu", "dense_flash_attn.cu")
        (sub / "bridge.cu").write_text(bridge)
        lib = sub / "libonecat_dense.so"
        command = [
            str(nvcc),
            "-std=c++17",
            "-O3",
            "-arch=sm_70",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-Xcompiler=-fPIC",
            "-Xptxas=-v",
            "-I",
            str(SOURCE.parent),
            "--shared",
            str(sub / "bridge.cu"),
            "-o",
            str(lib),
        ]
        (out / f"{name}.patch").write_text("".join(difflib.unified_diff(source.splitlines(True), derived.splitlines(True), fromfile="vendor", tofile=name)))
        with (out / f"{name}-build.log").open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=480)
        records[name] = {"built": result.returncode == 0, "alias": alias, "min_blocks": blocks, "shared_bytes": 49152 if alias else 81920}
        if result.returncode == 0 and lib.is_file():
            paths[name] = str(lib)
            records[name]["library_sha256"] = counters.sha256_file(lib)
        else:
            records[name]["built"] = False
    return paths, records


def replay(capture, tokens, libraries):
    import torch

    with torch.inference_mode():
        if torch.cuda.get_device_capability() != (7, 0):
            raise RuntimeError("Replay requires SM70")
        data = torch.load(capture, map_location="cpu", weights_only=True)
        inputs = tuple(data[key].to("cuda").unsqueeze(0).transpose(1, 2).contiguous() for key in ("q", "k", "v"))
        reference = data["reference"].to("cuda").reshape(1, tokens, 16, 128)
        del data
        if any(t.shape != (1, 16, tokens, 128) or t.dtype != torch.float16 for t in inputs) or reference.dtype != torch.float16:
            raise RuntimeError("Unexpected capture geometry")
        output = torch.empty((1, tokens, 16, 128), device="cuda", dtype=torch.float16)
        stream = torch.cuda.current_stream().cuda_stream
        funcs = {}
        records = {}
        for name, path in libraries.items():
            lib = ctypes.CDLL(path)
            fn = lib.lingbot_onecat_forward
            fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
            fn.restype = ctypes.c_int
            funcs[name] = (lib, fn)

        def invoke(name):
            fn = funcs[name][1]
            rc = fn(*(x.data_ptr() for x in inputs), output.data_ptr(), 1, tokens, 16, 128, torch.cuda.current_device(), stream)
            if rc:
                raise RuntimeError(f"{name} CUDA launch failure: {rc}")

        for name in funcs:
            output.fill_(float("nan"))
            invoke(name)
            torch.cuda.synchronize()
            exact = bool(torch.equal(output.view(torch.int16), reference.contiguous().view(torch.int16)))
            finite = bool(torch.isfinite(output).all().item())
            records[name] = {"exact": exact, "finite": finite, "kernel_ms": []}
            if name == BASELINE and not (exact and finite):
                raise RuntimeError("Accepted kernel failed captured output parity")
        valid = [name for name, record in records.items() if record["exact"] and record["finite"]]
        for name in valid:
            for _ in range(2):
                invoke(name)
        torch.cuda.synchronize()
        # Interleave and rotate, rather than timing all samples of one kernel consecutively.
        for index in range(REPEATS):
            order = valid[index % len(valid) :] + valid[: index % len(valid)]
            for name in order:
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
            record = records[name]
            record["exact"] = bool(torch.equal(output.view(torch.int16), reference.contiguous().view(torch.int16)))
            record["finite"] = bool(torch.isfinite(output).all().item())
            if not (record["exact"] and record["finite"]):
                record["kernel_ms"] = []
                if name == BASELINE:
                    raise RuntimeError("Accepted kernel failed final parity check")
        for record in records.values():
            if record["kernel_ms"]:
                record["median_ms"] = statistics.median(record["kernel_ms"])
                record["speedup"] = statistics.median(a / b for a, b in zip(records[BASELINE]["kernel_ms"], record["kernel_ms"]))
        print("Phase 47 replay result: " + json.dumps({"tokens": tokens, "variants": records}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--captures", type=Path, help="Completed Phase 46 directory containing capture_manifest.json")
    p.add_argument("--replay", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--tokens", type=int, help=argparse.SUPPRESS)
    p.add_argument("--libraries", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.replay:
        replay(args.replay, args.tokens, profile.read_json(args.libraries))
        return
    if not args.captures:
        p.error("--captures is required")
    signal.signal(signal.SIGTERM, bench.interrupted)
    previous = profile.read_json(args.captures / "summary.json")
    if not previous["complete"] or previous["frames"] != 97 or not all(previous["results"][name]["counter_replay"]["exact"] for name in profile.ANCHORS):
        raise RuntimeError("Completed Phase 46 exact hardware profiles required")
    os.environ.update(CUDA_VISIBLE_DEVICES="0", PYTHONPATH=str(bench.ROOT), CUDA_HOME="/usr/local/cuda-12.9")
    gpu = sweep.checked_gpu(previous["gpu"]["uuid"])
    hashes = profile.validate_libraries(previous["libraries"])
    captures = counters.reuse_entries(args.captures, profile.ANCHORS)
    out = bench.ROOT / "reference-results" / f"performance-phase47-long-occupancy-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    local = out.with_name("." + out.name + "-build")
    local.mkdir()
    summary = {
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "frames": 97,
        "gpu": gpu,
        "results": {},
        "complete": False,
        "phase46_commit": previous["commit"],
        "libraries": hashes,
        "captures": captures,
    }
    try:
        libraries, summary["builds"] = build_variants(out, local)
        sweep.write_json(out / "libraries.json", libraries)
        if len(libraries) == 1:
            raise RuntimeError("No experimental kernel compiled")
        for prompt, capture in captures.items():
            work = out / prompt
            work.mkdir()
            cli = [sys.executable, str(Path(__file__).resolve()), "--replay", capture["path"], "--tokens", str(capture["tokens"]), "--libraries", str(out / "libraries.json")]
            log = work / "replay.log"
            print(f"Phase 47: {prompt} ({capture['tokens']} tokens)", flush=True)
            bench.supervised_run(cli, log, work / "telemetry.jsonl", sweep.checked_gpu(gpu["uuid"]))
            rows = re.findall(r"Phase 47 replay result: (.+)", log.read_text())
            if len(rows) != 1:
                raise RuntimeError("Missing unique replay result")
            result = json.loads(rows[0])
            if result["tokens"] != capture["tokens"] or not result["variants"][BASELINE]["exact"]:
                raise RuntimeError("Replay provenance mismatch")
            summary["results"][prompt] = result
            sweep.write_json(out / "summary.json", summary)
        summary["comparison"] = {}
        for name in VARIANTS:
            records = [result["variants"].get(name, {}) for result in summary["results"].values()]
            qualifies = all(record.get("exact") and record.get("finite") and record.get("kernel_ms") for record in records)
            summary["comparison"][name] = {"exact_all_three": bool(qualifies)}
            if qualifies:
                summary["comparison"][name]["median_speedup"] = statistics.median(record["speedup"] for record in records)
                summary["comparison"][name]["faster_all_three"] = all(record["speedup"] > 1 for record in records)
        summary["complete"] = True
    except BaseException as error:
        summary["error"] = str(error)
        raise
    finally:
        sweep.write_json(out / "summary.json", summary)
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
