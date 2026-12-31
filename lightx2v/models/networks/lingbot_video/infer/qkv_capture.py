"""One-shot diagnostic export of real reference Q/K/V projections."""

from pathlib import Path

import torch
from loguru import logger


def capture_qkv(path, attention, tokens, q, k, v):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if tokens.dtype != torch.float16 or not tokens.is_cuda:
        raise ValueError("QKV capture requires FP16 CUDA inference")

    def cpu(tensor):
        if tensor is None:
            return None
        result = tensor.detach().cpu()
        if result.stride() != tensor.stride():
            raise ValueError("QKV capture changed tensor strides")
        return result

    data = {"format_version": 1, "tokens": cpu(tokens)}
    for name, output in zip(("q", "k", "v"), (q, k, v)):
        module = getattr(attention, "to_" + name)
        if module.has_lora_branch:
            raise ValueError("QKV capture requires offline-merged LoRA")
        data[name + "_weight"] = cpu(module._get_actual_weight())
        data[name + "_bias"] = cpu(module._get_actual_bias()) if module.bias is not None else None
        data[name + "_reference"] = cpu(output.flatten(1))
    temp = path.with_suffix(".tmp")
    try:
        torch.save(data, temp)
        temp.replace(path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    logger.info("LingBot QKV operands saved: {}; tokens={}", path, tokens.shape[0])
