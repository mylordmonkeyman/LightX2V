"""Phase 48: diagnose Phase 47 parity failures and pilot a direct-staging kernel."""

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
import benchmark_v100_attention_occupancy as pilot
import benchmark_v100_long_profile as profile
import benchmark_v100_long_sweep as sweep
import benchmark_v100_residency as bench

BASELINE = pilot.BASELINE
REBUILD = "rebuild-control"
DIRECT = "bm64-alias-direct-lb2"


def generate_direct(source):
    """Keep the 128-key arithmetic, but stage K/V after their previous users finish."""
    derived = pilot.generate(source, True, 2)
    start = derived.index("  auto ld_full = ", derived.index("struct FlashRegPSmem"))
    end = derived.index("  DenseOAccum<kHeadDim> o0;", start)
    derived = (
        derived[:start]
        + """  auto stage = [&](const __half* base, int32_t tile, bool value, bool full) {
    const __half* ptr = base + bh_off + c8 * 8;
#pragma unroll 1
    for (int32_t p = 0; p < kPasses; ++p) {
      const int32_t r = r0 + p * kRowsPerPass;
      const int32_t rr = tile + r;
      const uint4 raw = (full || rr < seq)
          ? __ldg(reinterpret_cast<const uint4*>(ptr + static_cast<int64_t>(rr) * kHeadDim))
          : z4;
      if (value) {
        *reinterpret_cast<uint4*>(&sm.K[r][v_c8_swz * 8]) =
            v_swap ? make_uint4(raw.z, raw.w, raw.x, raw.y) : raw;
      } else {
        *reinterpret_cast<uint4*>(&sm.K[r][swz_c8(r, c8) * 8]) = raw;
      }
    }
  };
  stage(k_base, 0, false, kBN <= seq);
  __syncthreads();

"""
        + derived[end:]
    )
    replace = pilot.replace_exact
    derived = replace(derived, "    // Issue V global loads BEFORE softmax so HBM/L2 latency hides behind EX2!\n    uint4 vr[kPasses];\n    ld_full(v_base, kv_tile, vr);\n", "")
    # The first occurrence belongs to the hot full-key loop, the second to the tail.
    mark = "    st_v(vr);"
    if derived.count(mark) != 2:
        raise RuntimeError("Unexpected V stage sites")
    derived = derived.replace(mark, "    stage(v_base, kv_tile, true, true);", 1)
    derived = replace(derived, mark, "    stage(v_base, full_end, true, false);")
    derived = replace(
        derived,
        "    // Issue next-K global loads BEFORE PV MMA so HBM latency hides behind PV!\n"
        "    const int32_t next_kv = kv_tile + kBN;\n"
        "    uint4 nk[kPasses];\n"
        "    if (next_kv + kBN <= seq) {\n"
        "      ld_full(k_base, next_kv, nk);\n"
        "    } else if (next_kv < seq) {\n"
        "      ld_safe(k_base, next_kv, nk);\n"
        "    }\n",
        "    const int32_t next_kv = kv_tile + kBN;\n",
    )
    derived = replace(derived, "      st_k(nk);", "      stage(k_base, next_kv, false, next_kv + kBN <= seq);")
    return replace(derived, "    uint4 vr[kPasses];\n    ld_safe(v_base, full_end, vr);\n", "")


def build(out, local, name, source, original):
    folder = local / name
    folder.mkdir()
    (folder / "dense_flash_attn.cu").write_text(source)
    bridge = (pilot.VENDOR / "bridge.cu").read_text().replace("csrc/sm70/kernels/vision/dense_flash_attn.cu", "dense_flash_attn.cu")
    (folder / "bridge.cu").write_text(bridge)
    lib = folder / "libonecat_dense.so"
    nvcc = Path(os.environ["CUDA_HOME"]) / "bin/nvcc"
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
        str(pilot.SOURCE.parent),
        "--shared",
        str(folder / "bridge.cu"),
        "-o",
        str(lib),
    ]
    (out / f"{name}.patch").write_text("".join(difflib.unified_diff(original.splitlines(True), source.splitlines(True), fromfile="vendor", tofile=name)))
    with (out / f"{name}-build.log").open("w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=480)
    if result.returncode or not lib.is_file():
        return {"built": False}
    return {"built": True, "path": str(lib), "sha256": counters.sha256_file(lib)}


def differences(output, reference):
    """Chunked diagnostics; signed-zero differences are reported separately."""
    import torch

    counts = {"bit_mismatches": 0, "value_mismatches": 0, "nonfinite": 0, "max_abs": 0.0, "sum_abs": 0.0, "max_ulp": 0, "ulp_1": 0, "ulp_2_to_4": 0, "ulp_gt4": 0}
    rows = [0] * 16
    heads = [0] * 16
    for start in range(0, output.shape[1], 1024):
        a = output[:, start : start + 1024]
        b = reference[:, start : start + 1024]
        ai, bi = a.view(torch.int16).int(), b.view(torch.int16).int()
        bits = ai != bi
        equal = a == b
        counts["bit_mismatches"] += int(bits.sum())
        counts["value_mismatches"] += int((~equal).sum())
        finite = torch.isfinite(a) & torch.isfinite(b)
        counts["nonfinite"] += int((~finite).sum())
        diff = torch.where(finite, (a.float() - b.float()).abs(), 0)
        counts["max_abs"] = max(counts["max_abs"], float(diff.max()))
        counts["sum_abs"] += float(diff.sum())
        # Map negative FP16 encodings in reverse order, collapse signed zero.
        ao = torch.where(ai < 0, -32768 - ai, ai)
        bo = torch.where(bi < 0, -32768 - bi, bi)
        ulp = torch.where(finite, (ao - bo).abs(), 0)
        counts["max_ulp"] = max(counts["max_ulp"], int(ulp.max()))
        counts["ulp_1"] += int((ulp == 1).sum())
        counts["ulp_2_to_4"] += int(((ulp >= 2) & (ulp <= 4)).sum())
        counts["ulp_gt4"] += int((ulp > 4).sum())
        row_counts = bits.sum(dim=(0, 2, 3)).tolist()
        for i, n in enumerate(row_counts):
            rows[(start + i) % 16] += n
        for i, n in enumerate(bits.sum(dim=(0, 1, 3)).tolist()):
            heads[i] += n
    counts["mean_abs"] = counts.pop("sum_abs") / output.numel()
    counts["elements"] = output.numel()
    counts["bit_mismatches_by_row_mod16"] = rows
    counts["bit_mismatches_by_head"] = heads
    counts["exact"] = counts["bit_mismatches"] == 0 and counts["nonfinite"] == 0
    return counts


def replay(capture, tokens, libraries):
    import torch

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
        funcs, results = {}, {}
        for name, path in libraries.items():
            lib = ctypes.CDLL(path)
            fn = lib.lingbot_onecat_forward
            fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
            fn.restype = ctypes.c_int
            funcs[name] = (lib, fn)

        def invoke(name):
            rc = funcs[name][1](*(x.data_ptr() for x in inputs), output.data_ptr(), 1, tokens, 16, 128, torch.cuda.current_device(), stream)
            if rc:
                raise RuntimeError(f"{name} CUDA launch failure: {rc}")

        for name in funcs:
            output.fill_(float("nan"))
            invoke(name)
            torch.cuda.synchronize()
            result = differences(output, reference)
            first = output.clone()
            output.fill_(float("nan"))
            invoke(name)
            torch.cuda.synchronize()
            result["repeat_bit_exact"] = bool(torch.equal(first.view(torch.int16), output.view(torch.int16)))
            del first
            if name == BASELINE and not (result["exact"] and result["repeat_bit_exact"]):
                raise RuntimeError("Accepted production control failed parity")
            results[name] = result
        # The rejected Phase 47 variants and rebuild are diagnostic only.
        valid = [BASELINE]
        if DIRECT in results and results[DIRECT]["exact"] and results[DIRECT]["repeat_bit_exact"]:
            valid.append(DIRECT)
        if DIRECT in valid:
            timings = {name: [] for name in valid}
            for name in valid:
                for _ in range(2):
                    invoke(name)
            torch.cuda.synchronize()
            for i in range(pilot.REPEATS):
                for name in valid if i % 2 == 0 else reversed(valid):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    invoke(name)
                    end.record()
                    end.synchronize()
                    timings[name].append(start.elapsed_time(end))
            for name in valid:
                output.fill_(float("nan"))
                invoke(name)
                torch.cuda.synchronize()
                if not torch.equal(output.view(torch.int16), reference.view(torch.int16)):
                    raise RuntimeError(f"{name} failed final timed parity")
                results[name]["kernel_ms"] = timings[name]
                results[name]["median_ms"] = statistics.median(timings[name])
                results[name]["speedup"] = statistics.median(a / b for a, b in zip(timings[BASELINE], timings[name]))
        print("Phase 48 replay result: " + json.dumps({"tokens": tokens, "variants": results}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, help="Completed Phase 47 directory")
    p.add_argument("--capture-source", type=Path, help="Completed Phase 46 directory")
    p.add_argument("--replay", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--tokens", type=int, help=argparse.SUPPRESS)
    p.add_argument("--libraries", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.replay:
        replay(args.replay, args.tokens, profile.read_json(args.libraries))
        return
    if not args.previous or not args.capture_source:
        p.error("--previous and --capture-source are required")
    signal.signal(signal.SIGTERM, bench.interrupted)
    prior = profile.read_json(args.previous / "summary.json")
    if not prior["complete"] or prior["frames"] != 97:
        raise RuntimeError("Completed Phase 47 required")
    os.environ.update(CUDA_VISIBLE_DEVICES="0", PYTHONPATH=str(bench.ROOT), CUDA_HOME="/usr/local/cuda-12.9")
    gpu = sweep.checked_gpu(prior["gpu"]["uuid"])
    hashes = profile.validate_libraries(prior["libraries"])
    captures = counters.reuse_entries(args.capture_source, profile.ANCHORS)
    if captures != prior["captures"]:
        raise RuntimeError("Phase 47 capture identity mismatch")
    paths = profile.read_json(args.previous / "libraries.json")
    for name, path in paths.items():
        expected = hashes["onecat_library_sha256"] if name == BASELINE else prior["builds"][name]["library_sha256"]
        if counters.sha256_file(Path(path)) != expected:
            raise RuntimeError(f"Phase 47 library identity mismatch: {name}")
    if set(paths) != {BASELINE, *pilot.VARIANTS}:
        raise RuntimeError("Expected all Phase 47 libraries")
    source = pilot.SOURCE.read_text()
    if hashlib.sha256(source.encode()).hexdigest() != pilot.SOURCE_SHA:
        raise RuntimeError("Unexpected vendor source identity")
    out = bench.ROOT / "reference-results" / f"performance-phase48-long-attention-diagnostics-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    local = out.with_name("." + out.name + "-build")
    local.mkdir()
    summary = {
        "commit": bench.command("git", "-C", str(bench.ROOT), "rev-parse", "HEAD"),
        "frames": 97,
        "gpu": gpu,
        "captures": captures,
        "libraries": hashes,
        "phase47_commit": prior["commit"],
        "results": {},
        "builds": {},
        "complete": False,
    }
    try:
        for name, derived in ((REBUILD, source), (DIRECT, generate_direct(source))):
            record = build(out, local, name, derived, source)
            summary["builds"][name] = record
            if record["built"]:
                paths[name] = record["path"]
            elif name == REBUILD:
                raise RuntimeError("Could not compile unchanged control")
        sweep.write_json(out / "libraries.json", paths)
        for prompt, capture in captures.items():
            work = out / prompt
            work.mkdir()
            cli = [sys.executable, str(Path(__file__).resolve()), "--replay", capture["path"], "--tokens", str(capture["tokens"]), "--libraries", str(out / "libraries.json")]
            log = work / "replay.log"
            print(f"Phase 48: {prompt} ({capture['tokens']} tokens)", flush=True)
            bench.supervised_run(cli, log, work / "telemetry.jsonl", sweep.checked_gpu(gpu["uuid"]))
            rows = re.findall(r"Phase 48 replay result: (.+)", log.read_text())
            if len(rows) != 1:
                raise RuntimeError("Missing unique replay result")
            result = json.loads(rows[0])
            if result["tokens"] != capture["tokens"] or not result["variants"][BASELINE]["exact"]:
                raise RuntimeError("Replay provenance mismatch")
            summary["results"][prompt] = result
            sweep.write_json(out / "summary.json", summary)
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
