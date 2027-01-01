"""Benchmark-only Phase 61 quantized expert staging; no production flags changed."""

import hashlib
import os
import runpy
import sys
from pathlib import Path
from time import perf_counter

EXPERT_SHAPES = {"w1": (128, 768, 2048), "w2": (128, 2048, 768), "w3": (128, 768, 2048)}
CODE_SUFFIX = ".phase61_codes"
SCALE_SUFFIX = ".phase61_scales"
VARIANTS = ("int8-g64", "convrot-int8-g64", "nf4-g64")


def expert_keys(index):
    return {f"blocks.{index}.ffn.experts.{name}": shape for name, shape in EXPERT_SHAPES.items()}


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    variant = os.environ["LINGBOT_PHASE61_VARIANT"]
    if variant not in VARIANTS:
        raise ValueError("Unsupported Phase 61 variant")
    library = Path(os.environ["LINGBOT_PHASE61_LIBRARY"])
    if hashlib.sha256(library.read_bytes()).hexdigest() != os.environ["LINGBOT_PHASE61_LIBRARY_SHA256"]:
        raise RuntimeError("Phase 60 library provenance mismatch")

    import torch
    from benchmark_v100_moe_quants import Dequant, encode
    from loguru import logger
    from v100_moe_convrot import ConvRot

    from lightx2v.models.networks.lingbot_video.infer.transformer_infer import LingBotVideoTransformerInfer
    from lightx2v.models.networks.lingbot_video.infer.v100_moe_dispatch import NativeMoEDispatch
    from lightx2v.models.networks.lingbot_video.infer.v100_moe_streams import ConcurrentMoEExperts
    from lightx2v.models.networks.lingbot_video.weights.transformer_weights import LingBotVideoBlockWeights

    base = variant.removeprefix("convrot-")
    rotated = base != variant
    dequant = None
    rotation = None
    original_infer = LingBotVideoTransformerInfer.infer
    original_load = LingBotVideoBlockWeights.load
    original_dispatch = NativeMoEDispatch.__call__
    expanded_blocks = 0
    rotated_dispatches = 0

    def unpack(code, scale, shape):
        result = torch.empty(shape, dtype=torch.float16, device=code.device)
        dequant(code, scale, result, base)
        return result

    def patched_load(self, weights):
        nonlocal expanded_blocks
        # Only streamed blocks contain compact codes. Resident blocks have
        # their quantized approximation materialized once on CPU, so their
        # normal packed allocation contains no retained compressed bank.
        keys = expert_keys(self.block_index)
        present = [key for key in keys if key + CODE_SUFFIX in weights]
        if not present:
            return original_load(self, weights)
        if len(present) != 3:
            raise RuntimeError("Incomplete compact expert bank")
        expanded = dict(weights)
        for key, shape in keys.items():
            expanded[key] = unpack(expanded.pop(key + CODE_SUFFIX), expanded.pop(key + SCALE_SUFFIX), shape)
        result = original_load(self, expanded)
        expanded_blocks += 1
        return result

    def patched_infer(self, block_weights, pre_infer_out):
        nonlocal dequant, rotation
        if not getattr(self, "_phase61_prepared", False):
            start = perf_counter()
            blocks = block_weights.cpu_reference_blocks
            resident = frozenset(self.reference_resident_indices)
            if len(blocks) != 48 or len(resident) != 18 or not self.reference_packed or not self.reference_double_host:
                raise RuntimeError("Phase 61 requires Phase 58 R18 packed double-host staging")
            device = pre_infer_out.hidden_states.device
            dequant = Dequant(library)
            if rotated:
                rotation = ConvRot(library)
                rotation.self_test()
            original_bytes = sum(t.numel() * t.element_size() for b in blocks for t in b.values())
            for index, block in enumerate(blocks):
                for key, shape in expert_keys(index).items():
                    source = block.pop(key)
                    if source.dtype != torch.float16 or tuple(source.shape) != shape or source.device.type != "cpu":
                        raise RuntimeError(f"Invalid source expert tensor {key}")
                    gpu = source.to(device).contiguous()
                    value = rotation.rotate(gpu, fp32=True) if rotated else gpu
                    code, scale = encode(value, base)
                    if index in resident:
                        # Same approximation as the streamed path; expansion
                        # is offline here and kept resident in FP16 at R18.
                        block[key] = unpack(code, scale, shape).cpu()
                    else:
                        block[key + CODE_SUFFIX] = code.cpu()
                        block[key + SCALE_SUFFIX] = scale.cpu()
                    del source, gpu, value, code, scale
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            sizes = [sum(t.numel() * t.element_size() for t in b.values()) for b in blocks]
            workspace = 4 * 2**30
            scratch = sum(torch.Size(shape).numel() * 2 for shape in EXPERT_SHAPES.values())
            required = sum(sizes[i] for i in resident) + 2 * max(s for i, s in enumerate(sizes) if i not in resident) + scratch + workspace
            free, _ = torch.cuda.mem_get_info(device)
            if required > free:
                raise RuntimeError("Phase 61 expanded-resident and streamed-unpack preflight failed")
            self._phase61_prepared = True
            logger.info(
                "Phase 61 preparation: variant={}, blocks=48, resident=18, quantized=48, original_bytes={}, staged_cpu_bytes={}, seconds={:.6f}",
                variant,
                original_bytes,
                sum(sizes),
                perf_counter() - start,
            )
        before_expanded, before_rotated = expanded_blocks, rotated_dispatches
        result = original_infer(self, block_weights, pre_infer_out)
        delta = expanded_blocks - before_expanded
        rotations = rotated_dispatches - before_rotated
        if delta != 30 or rotations != (48 if rotated else 0):
            raise RuntimeError(f"Incorrect Phase 61 streamed expansion/rotation coverage: {delta}/{rotations}")
        logger.info("Phase 61 pass coverage: expanded_streamed={}, rotated_dispatches={}", delta, rotations)
        return result

    def rotated_dispatch(self, tokens, ids):
        nonlocal rotated_dispatches
        result = original_dispatch(self, rotation.rotate(tokens), ids)
        rotated_dispatches += 1
        return result

    def rotated_experts(self, moe, permuted, unused, counts, expert_activation):
        if self.count != 2 or self.use_parent:
            raise RuntimeError("Phase 61 requires the accepted two-worker schedule")
        result = rotation.run_fp16(moe, permuted, unused, counts, expert_activation, workers=self.workers)
        self.calls += 1
        return result

    LingBotVideoTransformerInfer.infer = patched_infer
    LingBotVideoBlockWeights.load = patched_load
    if rotated:
        NativeMoEDispatch.__call__ = rotated_dispatch
        ConcurrentMoEExperts.__call__ = rotated_experts
    runpy.run_module("lightx2v.infer", run_name="__main__")


if __name__ == "__main__":
    main()
