"""Bounded dense attention layout experiments for the V100 reference path."""

import statistics

import torch
import torch.nn.functional as F
from loguru import logger


def dense_attention(q, k, v, layout="native"):
    """All query rows attend all keys; no masking, sparsity or quantization."""
    q, k, v = (t.unsqueeze(0).transpose(1, 2) for t in (q, k, v))
    if layout == "head_major":
        q, k, v = (t.contiguous() for t in (q, k, v))
    if layout in ("chunk4096", "chunk8192"):
        chunk = int(layout.removeprefix("chunk"))
        result = torch.empty_like(q)
        for start in range(0, q.shape[2], chunk):
            end = min(start + chunk, q.shape[2])
            result[:, :, start:end] = F.scaled_dot_product_attention(q[:, :, start:end], k, v)
    elif layout in ("native", "head_major"):
        result = F.scaled_dot_product_attention(q, k, v)
    else:
        raise ValueError(f"Unknown LingBot attention layout: {layout}")
    return result.transpose(1, 2).reshape(q.shape[2], -1)


def probe_dense_attention(q, k, v, reference):
    """Compare real operands once; do not return candidate outputs to the model."""
    # The production block's lookahead H2D may still be active. Finish it
    # before the isolated comparison (this is a diagnostic, not a speed run).
    torch.cuda.synchronize(q.device)
    logger.info("LingBot attention probe: shape={}, dtype={}, q_stride={}, k_stride={}, v_stride={}", tuple(q.shape), q.dtype, q.stride(), k.stride(), v.stride())
    for layout in ("native", "head_major", "chunk4096", "chunk8192"):
        warm = dense_attention(q, k, v, layout)
        del warm
        torch.cuda.synchronize(q.device)
        times = []
        for _ in range(3):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            output = dense_attention(q, k, v, layout)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
            if len(times) < 3:
                del output
        delta = (output.float() - reference.float()).abs()
        logger.info(
            "LingBot attention probe: layout={}, median_ms={:.3f}, min_ms={:.3f}, max_ms={:.3f}, finite={}, exact={}, mean_abs={:.8g}, max_abs={:.8g}",
            layout,
            statistics.median(times),
            min(times),
            max(times),
            bool(torch.isfinite(output).all().item()),
            bool(torch.equal(output, reference)),
            delta.mean().item(),
            delta.max().item(),
        )
        del output, delta
