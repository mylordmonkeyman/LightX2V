"""Phase 19: CPU transformer checkpoint loader replay on real shards."""

import argparse
import hashlib
import json
import os
import resource
import signal
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from benchmark_v100_residency import MODEL, ROOT, assert_device, command, gpu_pids, gpu_sample, interrupted, supervised_run

# Same sensitive-layer selection as LingBotVideoTransformerModel.
SENSITIVE = (
    "time_embedder",
    "time_modulation",
    "scale_shift_table",
    "norm",
    "norm1",
    "norm2",
    "norm_q",
    "norm_k",
    "norm_post_attn",
    "norm_post_ffn",
    "norm_out",
    "norm_out_modulation",
    "router",
)
MODES = (("baseline-first", 1, None), ("serial-8", 1, 8), ("parallel-2x8", 2, 8), ("parallel-4x4", 4, 4), ("parallel-2x16", 2, 16), ("parallel-4x8", 4, 8), ("baseline-last", 1, None))


def mem_available():
    return int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))) * 1024


def worker(out, name, workers):
    import torch
    from safetensors import safe_open

    from lightx2v.models.networks.base_model import BaseTransformerModel
    from lightx2v.utils.envs import GET_DTYPE, GET_SENSITIVE_DTYPE

    manifest = json.loads((out / "manifest.json").read_text())
    paths = [p["path"] for p in manifest["shards"]]
    loader = SimpleNamespace(config={}, device=torch.device("cpu"), _checkpoint_metadata=None)
    loader._record_checkpoint_metadata = lambda _tensors: None
    if GET_DTYPE() != torch.float16 or GET_SENSITIVE_DTYPE() != torch.float32:
        raise RuntimeError("Expected production FP16 and sensitive FP32")
    # Only the selected shards are retained. Avoid holding two converted copies.
    available = mem_available()
    if available < manifest["required_available_bytes"]:
        raise RuntimeError("Insufficient available host memory for bounded shard replay")

    def load(path):
        threads = torch.get_num_threads()
        start = perf_counter()
        tensors = BaseTransformerModel._load_safetensor_to_dict(loader, path, False, SENSITIVE)
        return tensors, dict(path=path, seconds=perf_counter() - start, threads=threads)

    source_dtypes = {}
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                dtype = f.get_slice(key).get_dtype()
                source_dtypes[dtype] = source_dtypes.get(dtype, 0) + 1
    start = perf_counter()
    if workers == 1:
        results = [load(path) for path in paths]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(load, paths))
    elapsed = perf_counter() - start
    # Hash all converted tensors outside the timed region. Hash raw contiguous
    # bytes and include shape/dtype in the manifest, including sensitive FP32.
    digest = hashlib.sha256()
    weight_bytes = 0
    tensor_count = 0
    unique = set()
    for tensors, _ in results:
        for key, tensor in sorted(tensors.items()):
            if key in unique:
                raise RuntimeError(f"Duplicate checkpoint key: {key}")
            unique.add(key)
            digest.update(json.dumps([key, list(tensor.shape), str(tensor.dtype)], separators=(",", ":")).encode() + b"\n")
            array = tensor.contiguous().reshape(-1).view(torch.uint8).numpy()
            digest.update(memoryview(array))
            weight_bytes += tensor.numel() * tensor.element_size()
            tensor_count += 1
    report = dict(
        name=name,
        workers=workers,
        requested_threads=os.environ.get("OMP_NUM_THREADS"),
        torch_threads=torch.get_num_threads(),
        torch_version=torch.__version__,
        seconds=elapsed,
        shard_results=[row for _, row in results],
        converted_bytes=weight_bytes,
        tensor_count=tensor_count,
        source_dtype_counts=source_dtypes,
        sha256=digest.hexdigest(),
        max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        host_available_initial_gib=available / 2**30,
        host_available_final_gib=mem_available() / 2**30,
    )
    (out / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path)
    p.add_argument("--name")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.worker:
        worker(args.worker, args.name, args.workers)
        return
    signal.signal(signal.SIGTERM, interrupted)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(ROOT))
    initial = gpu_sample()
    assert_device(initial)
    if gpu_pids() or initial["used"] > 1024:
        raise RuntimeError("GPU 0 not idle")
    commit = command("git", "-C", str(ROOT), "rev-parse", "HEAD")
    if command("git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files have local changes")
    shards = sorted(Path(MODEL, "transformer").glob("diffusion_pytorch_model-*-of-*.safetensors"), key=lambda p: (-p.stat().st_size, p.name))[:4]
    if len(shards) != 4:
        raise RuntimeError("Expected at least four real checkpoint shards")
    shards = sorted(shards)
    sizes = [p.stat().st_size for p in shards]
    # Four ~4.5 GB shards only, conservative host allowance for source pages,
    # converted tensors and transient float buffers. Not a VRAM constraint.
    required = int(sum(sizes) * 2.5) + 4 * 2**30
    out = ROOT / "reference-results" / f"performance-phase19-checkpoint-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    manifest = dict(
        commit=commit,
        shards=[dict(path=str(p), bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in shards],
        required_available_bytes=required,
        affinity=sorted(os.sched_getaffinity(0)),
        gpu=initial,
        inherited_threads={key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summary = dict(accepted=False, trials=[])
    original_env = {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    print(f"Running checkpoint loader replay; monitor {out}", flush=True)
    try:
        for name, workers, threads in MODES:
            for key, value in original_env.items():
                if threads is not None:
                    os.environ[key] = str(threads)
                elif value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            before = gpu_sample()
            assert_device(before)
            if gpu_pids() or before["used"] > 1024 or before["uuid"] != initial["uuid"]:
                raise RuntimeError("GPU idle/identity check failed")
            print(f"Running {name}", flush=True)
            supervised_run(
                [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(out), "--name", name, "--workers", str(workers)], out / f"{name}.log", out / f"{name}-telemetry.jsonl", before
            )
            trial = json.loads((out / f"{name}.json").read_text())
            if summary["trials"] and trial["sha256"] != summary["trials"][0]["sha256"]:
                raise RuntimeError(f"Converted checkpoint parity failed for {name}")
            summary["trials"].append(trial)
        for p, row in zip(shards, manifest["shards"]):
            if p.stat().st_size != row["bytes"] or p.stat().st_mtime_ns != row["mtime_ns"]:
                raise RuntimeError("Source checkpoint changed during benchmark")
        control = statistics.median([summary["trials"][0]["seconds"], summary["trials"][-1]["seconds"]])
        summary["baseline_median_s"] = control
        summary["speedups"] = {row["name"]: control / row["seconds"] for row in summary["trials"]}
        summary["speedups_vs_last_baseline"] = {row["name"]: summary["trials"][-1]["seconds"] / row["seconds"] for row in summary["trials"]}
        summary["accepted"] = True
    except BaseException as exc:
        summary["error"] = str(exc)
        raise
    finally:
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
