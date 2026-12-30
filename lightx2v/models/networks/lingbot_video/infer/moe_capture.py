"""One-shot diagnostic export of real LingBot routed expert operands."""

from pathlib import Path

import torch
from loguru import logger


def capture_routed_moe(path, moe, tokens, ids, scales, result):
    if type(moe).__name__ != "TorchExpertLoopFusedMoE" or not moe.split_swiglu:
        raise ValueError("Phase 15 capture requires split SwiGLU expert loop")
    if not all(bias is None for bias in (*moe.fc1_biases, *moe.fc2_biases)):
        raise ValueError("Phase 15 capture expects unbiased routed experts")
    if tokens.dtype != torch.float16 or moe.weight_dtype != torch.float16:
        raise ValueError("Phase 15 capture expects FP16 routed expert operands")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix(".tmp")

    # Do not stack on GPU (particularly when residency is high). CPU copies
    # are bounded to this one block and kept outside the benchmark ZIP.
    def cpu(value):
        return value.detach().to("cpu").contiguous()

    data = {
        "format_version": 1,
        "tokens": cpu(tokens),
        "ids": cpu(ids),
        "scales": cpu(scales),
        "reference": cpu(result),
        "fc1": torch.stack([cpu(t) for t in moe.fc1_weights]),
        "gate": torch.stack([cpu(t) for t in moe.fc1_gate_weights]),
        "fc2": torch.stack([cpu(t) for t in moe.fc2_weights]),
    }
    try:
        torch.save(data, temp)
        temp.replace(path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    logger.info("LingBot MoE operands saved: {}; tokens={}, experts={}, top_k={}", path, tokens.shape[0], moe.num_experts, ids.shape[1])
