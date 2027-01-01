"""Benchmark-only compressed-resident G32 and fused channelwise expert execution."""

import hashlib
import os
import runpy
import sys
from pathlib import Path
from time import perf_counter

from scripts.lingbot_video.phase61_video_entry import CODE_SUFFIX, SCALE_SUFFIX, expert_keys


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    count = int(os.environ["LINGBOT_PHASE61B_RESIDENT"])
    if count not in (18, 36):
        raise ValueError("Expected R18 or R36")
    variant = os.environ.get("LINGBOT_PHASE61B_VARIANT", f"int8-g32-r{count}")
    fused = variant.startswith(("int8-channel-fused-", "convrot-int8-channel-fused-"))
    rotated = variant.startswith("convrot-")
    if variant not in (f"int8-g32-r{count}", f"int8-channel-fused-r{count}", f"convrot-int8-channel-fused-r{count}"):
        raise ValueError("Unknown compact candidate")
    library = Path(os.environ["LINGBOT_PHASE61_LIBRARY"])
    if hashlib.sha256(library.read_bytes()).hexdigest() != os.environ["LINGBOT_PHASE61_LIBRARY_SHA256"]:
        raise RuntimeError("Phase 60B library provenance mismatch")

    import torch
    from benchmark_v100_moe_postscale import encode_group
    from benchmark_v100_moe_quants import encode_channel
    from loguru import logger
    from v100_moe_convrot import ConvRot
    from v100_moe_fused_w8a16 import FusedW8A16
    from v100_moe_postscale import ExpertRunner, PostScale

    from lightx2v.common.ops.moe.fused_moe import TorchExpertLoopFusedMoE
    from lightx2v.models.networks.lingbot_video.infer.transformer_infer import LingBotVideoTransformerInfer
    from lightx2v.models.networks.lingbot_video.infer.v100_moe_dispatch import NativeMoEDispatch
    from lightx2v.models.networks.lingbot_video.infer.v100_moe_streams import ConcurrentMoEExperts
    from lightx2v.models.networks.lingbot_video.weights.transformer_weights import LingBotVideoBlockWeights

    class CompactMoE(TorchExpertLoopFusedMoE):
        def _run_experts(self, *args, **kwargs):
            raise RuntimeError("Compact expert bank requires the bounded expert runner")

    original_infer = LingBotVideoTransformerInfer.infer
    original_load = LingBotVideoBlockWeights.load
    original_dispatch = NativeMoEDispatch.__call__
    backend = rotation = None
    bound = executed = rotated_dispatches = 0

    def patched_load(self, weights):
        nonlocal bound
        keys = expert_keys(self.block_index)
        if not all(key + CODE_SUFFIX in weights and key + SCALE_SUFFIX in weights for key in keys):
            raise RuntimeError("Incomplete compact expert bank")
        if self.ffn.moe_backend != "torch_expert_loop" or not self.ffn.use_moe:
            raise RuntimeError("Expected split expert-loop block")
        banks = {}
        for key, shape in keys.items():
            q, s = weights[key + CODE_SUFFIX], weights[key + SCALE_SUFFIX]
            scale_shape = shape[:-1] if fused else (*shape[:-1], shape[-1] // 32)
            scale_dtype = torch.float32 if fused else torch.float16
            if tuple(q.shape) != shape or tuple(s.shape) != scale_shape or q.dtype != torch.int8 or s.dtype != scale_dtype:
                raise RuntimeError("Invalid compact bank geometry")
            banks[key.rsplit(".", 1)[1]] = (q, s)
        # Normal attention, router and shared expert binding. Do not pass
        # compact codes to an FP16 tensor loader or expand the full bank.
        self.ffn._modules.pop("experts")
        del self.ffn.experts
        self.ffn._build_fused_moe = lambda: None
        original_load(self, weights)
        # Logical geometry/dtype for the existing routing implementation.
        # These zero-stride views share one scalar; fallback execution is
        # explicitly prohibited by CompactMoE._run_experts.
        scalar = torch.zeros(1, device=banks["w1"][0].device, dtype=torch.float16)
        w3, w1, w2 = (scalar.expand_as(banks[name][0]) for name in ("w3", "w1", "w2"))
        moe = CompactMoE(w3, w2, "swiglu", fc1_gate_weight=w1)
        if any(t.untyped_storage().nbytes() != 2 for t in (*moe.fc1_weights, *moe.fc1_gate_weights, *moe.fc2_weights)):
            raise RuntimeError("Unexpected full FP16 bank materialization")
        moe.compact_banks = tuple(banks[name] for name in ("w3", "w1", "w2"))
        self.ffn.add_module("fused_moe", moe)
        bound += 1

    def patched_experts(self, moe, permuted, unused, counts, expert_activation):
        nonlocal executed
        if not isinstance(moe, CompactMoE) or self.count != 2 or self.use_parent or expert_activation is None:
            raise RuntimeError("Expected compact two-worker expert execution")
        runner = getattr(self, "_phase61b_runner", None)
        if runner is None:
            runner = ExpertRunner(backend, self.workers, None, rotation, fused, True, 0 if fused else 32, fused=fused)
            self._phase61b_runner = runner
        runner.banks = moe.compact_banks
        try:
            result = runner(moe, permuted, unused, counts, expert_activation)
        finally:
            runner.banks = None
        self.calls += 1
        executed += 1
        return result

    def rotated_dispatch(self, tokens, ids):
        nonlocal rotated_dispatches
        result = original_dispatch(self, rotation.rotate(tokens), ids)
        rotated_dispatches += 1
        return result

    def patched_infer(self, block_weights, pre_infer_out):
        nonlocal backend, rotation
        first = not getattr(self, "_phase61b_prepared", False)
        if first:
            start = perf_counter()
            blocks = block_weights.cpu_reference_blocks
            if len(blocks) != 48 or len(self.reference_resident_indices) != count or not self.reference_packed or not self.reference_double_host:
                raise RuntimeError("Expected packed double-host reference staging")
            device = pre_infer_out.hidden_states.device
            backend = FusedW8A16(library) if fused else PostScale(library)
            backend.self_test()
            if rotated:
                rotation = ConvRot(library)
                rotation.self_test()
            original_bytes = sum(t.numel() * t.element_size() for block in blocks for t in block.values())
            for index, block in enumerate(blocks):
                for key, shape in expert_keys(index).items():
                    source = block.pop(key)
                    if source.dtype != torch.float16 or tuple(source.shape) != shape or source.device.type != "cpu":
                        raise RuntimeError(f"Invalid expert tensor {key}")
                    gpu = source.to(device).contiguous()
                    value = rotation.rotate(gpu, fp32=True) if rotated else gpu
                    q, s = encode_channel(value) if fused else encode_group(value, 32)
                    block[key + CODE_SUFFIX] = q.cpu()
                    block[key + SCALE_SUFFIX] = s.cpu()
                    del source, gpu, value, q, s
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            compact_bytes = sum(t.numel() * t.element_size() for block in blocks for t in block.values())
            self._phase61b_prepared = True
            logger.info(
                "Phase 61B preparation: variant={}, blocks=48, resident={}, quantized=48, original_bytes={}, staged_cpu_bytes={}, seconds={:.6f}",
                variant,
                count,
                original_bytes,
                compact_bytes,
                perf_counter() - start,
            )
        before = (bound, executed)
        before_gemm = backend.gemm_counts.get("fused_wmma", 0)
        before_rotated = rotated_dispatches
        result = original_infer(self, block_weights, pre_infer_out)
        delta = (bound - before[0], executed - before[1])
        if delta != (48 if first else 48 - count, 48):
            raise RuntimeError(f"Incorrect Phase 61B coverage: {delta}")
        logger.info("Phase 61B pass coverage: bound={}, executed={}", *delta)
        if fused:
            calls = backend.gemm_counts.get("fused_wmma", 0) - before_gemm
            rotations = rotated_dispatches - before_rotated
            if calls <= 0 or calls % 3 or rotations != (48 if rotated else 0):
                raise RuntimeError("Incorrect fused GEMM or rotation coverage")
            logger.info("Phase 61B fused coverage: gemms={}, rotations={}", calls, rotations)
        return result

    LingBotVideoTransformerInfer.infer = patched_infer
    LingBotVideoBlockWeights.load = patched_load
    ConcurrentMoEExperts.__call__ = patched_experts
    if rotated:
        NativeMoEDispatch.__call__ = rotated_dispatch
    runpy.run_module("lightx2v.infer", run_name="__main__")


if __name__ == "__main__":
    main()
