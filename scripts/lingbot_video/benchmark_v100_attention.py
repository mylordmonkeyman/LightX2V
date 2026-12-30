"""Offline dense FP16 SM70 benchmark; never changes production attention."""

import argparse
import importlib
import math
import statistics

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def sdpa(q, k, v, chunk):
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        if not chunk:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            out = torch.empty_like(q)
            for i in range(0, q.shape[2], chunk):
                out[:, :, i : i + chunk] = F.scaled_dot_product_attention(q[:, :, i : i + chunk], k, v)
    return out.transpose(1, 2).contiguous()


def measure(fn, warmup, repeats, graph):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    if graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = fn()
        run = g.replay
    else:
        run = fn
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        value = run()
        end.record()
        end.synchronize()
        if not graph:
            out = value
        times.append(start.elapsed_time(end))
    print(f"median_ms={statistics.median(times):.3f} min_ms={min(times):.3f} max_ms={max(times):.3f} peak_GiB={torch.cuda.max_memory_allocated() / 2**30:.3f}", flush=True)
    return out


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["native", "chunk4096", "ai-bond", "onecat", "adapter"], default="chunk4096")
    p.add_argument("--adapter", help="module:function accepting q,k,v [B,S,H,D], scale, causal=False, returning same layout")
    p.add_argument("--capture", help="trusted local .pt file from LingBot's diagnostic")
    p.add_argument("--seq", type=int, default=20896)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--graph", action="store_true")
    a = p.parse_args()
    if a.warmup < 1 or a.repeats < 1 or a.seq < 1:
        p.error("warmup, repeats and seq must be positive")
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("This benchmark targets SM70")
    if a.capture:
        data = torch.load(a.capture, map_location="cpu", weights_only=True)
        q, k, v = (data[key].cuda().unsqueeze(0) for key in ("q", "k", "v"))
        ref = data["reference"].cuda().reshape_as(q)
        del data
    else:
        torch.manual_seed(20261226)
        q, k, v = (torch.randn((1, a.seq, 16, 128), device="cuda", dtype=torch.float16) for _ in range(3))
        ref = sdpa(q, k, v, 4096)
    if any(t.shape != q.shape or t.dtype != torch.float16 for t in (q, k, v)):
        raise ValueError("Expected equal-shaped FP16 Q/K/V")
    print(f"GPU={torch.cuda.get_device_name()} torch={torch.__version__} CUDA={torch.version.cuda} shape={tuple(q.shape)} capture={bool(a.capture)} backend={a.backend} graph={a.graph}", flush=True)
    if a.backend in ("native", "chunk4096"):

        def fn():
            return sdpa(q, k, v, 4096 if a.backend == "chunk4096" else 0)
    else:
        if a.backend == "ai-bond":
            from flash_attn_v100 import flash_attn_func
        elif a.backend == "onecat":
            from lightx2v.models.networks.lingbot_video.infer.onecat_adapter import attention as flash_attn_func
        else:
            if not a.adapter:
                p.error("--adapter is required for adapter backend")
            module, name = a.adapter.split(":", 1)
            flash_attn_func = getattr(importlib.import_module(module), name)

        def fn():
            return flash_attn_func(q, k, v, softmax_scale=1 / math.sqrt(q.shape[-1]), causal=False)

    out = measure(fn, a.warmup, a.repeats, a.graph)
    if out.shape != ref.shape or out.dtype != ref.dtype:
        raise ValueError(f"Unexpected output shape/dtype {out.shape} {out.dtype}")
    delta = out.float() - ref.float()
    finite = bool(torch.isfinite(out).all().item())
    rms = delta.square().mean().sqrt()
    rel = rms / ref.float().square().mean().sqrt().clamp_min(1e-12)
    print(f"finite={finite} exact={torch.equal(out, ref)} mean_abs={delta.abs().mean().item():.8g} max_abs={delta.abs().max().item():.8g} relative_rms={rel.item():.8g}", flush=True)
    if not finite:
        raise RuntimeError("Non-finite attention output")


if __name__ == "__main__":
    main()
