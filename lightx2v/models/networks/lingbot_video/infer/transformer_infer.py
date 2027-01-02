import json
from contextlib import nullcontext
from importlib import import_module
from math import sqrt
from os import environ
from time import perf_counter

import torch
import torch.nn.functional as F
from loguru import logger

from lightx2v.common.offload.resident import uniform_resident_indices
from lightx2v.common.transformer_infer.transformer_infer import BaseTransformerInfer
from lightx2v.models.networks.lingbot_video.infer.attention_probe import dense_attention, probe_dense_attention
from lightx2v.models.networks.lingbot_video.infer.moe_capture import capture_routed_moe
from lightx2v.models.networks.lingbot_video.infer.reference_packed import PackedReferenceStorage, packed_layout
from lightx2v.models.networks.lingbot_video.infer.reference_prefetch import ReferenceBlockPrefetch
from lightx2v.models.networks.lingbot_video.infer.reference_residency_budget import estimate_residency
from lightx2v.models.networks.lingbot_video.weights.transformer_weights import LingBotVideoBlockWeights
from lightx2v.utils.envs import GET_DTYPE

ONECAT_ADAPTER_MODULE = "lightx2v.models.networks.lingbot_video.infer.onecat_adapter"


class LingBotVideoTransformerInfer(BaseTransformerInfer):
    def __init__(self, config):
        self.config = config
        self.compute_dtype = GET_DTYPE()
        self.hidden_size = int(config.get("hidden_size", 2048))
        self.num_heads = int(config.get("num_attention_heads", 16))
        self.head_dim = self.hidden_size // self.num_heads
        self.num_experts = int(config.get("num_experts", 128))
        self.top_k = int(config.get("num_experts_per_tok", 8))
        self.score_func = config.get("score_func", "sigmoid")
        self.norm_topk_prob = bool(config.get("norm_topk_prob", True))
        self.n_group = config.get("n_group", 4)
        self.topk_group = config.get("topk_group", 2)
        self.route_scale = float(config.get("routed_scaling_factor", 2.5))
        self.init_compile(config)
        count = config.get("lingbot_reference_resident_blocks", 0)
        self.reference_resident_indices = uniform_resident_indices(int(config["depth"]), count)
        self.reference_auto_residency = config.get("lingbot_reference_auto_residency", False)
        if type(self.reference_auto_residency) is not bool:
            raise ValueError("lingbot_reference_auto_residency must be boolean")
        self.reference_resident_cap = count
        if self.reference_auto_residency:
            if count > 18 or int(config["depth"]) != 48:
                raise ValueError("Automatic residency requires the 48-block model and cap 0..18")
            self.reference_resident_indices = ()
        self.reference_prefetch = config.get("lingbot_reference_async_prefetch", False)
        self.reference_threaded_prefetch = config.get("lingbot_reference_threaded_prefetch", False)
        if self.reference_threaded_prefetch and not self.reference_prefetch:
            raise ValueError("Threaded prefetch requires async reference prefetch")
        if (count or self.reference_prefetch) and not (config.get("cpu_offload", False) and config.get("lingbot_video_reference_offload", False)):
            raise ValueError("LingBot reference residency requires reference CPU block offload")
        self.reference_packed = config.get("lingbot_reference_packed_staging", False)
        if self.reference_packed and (not self.reference_prefetch or (not count and not self.reference_auto_residency)):
            raise ValueError("Packed staging pilot requires async reference prefetch and positive static residency")
        self.reference_double_host = config.get("lingbot_reference_double_host", False)
        if self.reference_double_host and (not self.reference_packed or not self.reference_threaded_prefetch):
            raise ValueError("Double host staging requires packed threaded prefetch")
        self.raw_host_pack = config.get("lingbot_raw_host_pack", False)
        if self.raw_host_pack and not self.reference_double_host:
            raise ValueError("Raw host pack pilot requires double host staging")
        if self.reference_auto_residency and not (
            self.reference_packed
            and self.reference_double_host
            and config.get("lingbot_compact_modulation", False)
            and config.get("lingbot_v100_moe_expert_streams") == 2
            and config.get("moe_backend") == "torch_expert_loop"
            and not config.get("lingbot_v100_moe_parent_stream", False)
            and self.compute_dtype == torch.float16
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability() == (7, 0)
        ):
            raise ValueError("Automatic residency requires Phase 58 SM70 FP16 packed double-host/two-worker compact modulation")
        self.reference_packed_storage = None
        self.reference_resident_blocks = {}
        self.profile_components = config.get("lingbot_profile_components", False)
        self.component_events = []
        self.profile_breakdown = config.get("lingbot_profile_breakdown", False)
        self.profile_expert_breakdown = config.get("lingbot_profile_expert_breakdown", False)
        self.profile_attention_breakdown = config.get("lingbot_profile_attention_breakdown", False)
        if self.profile_attention_breakdown and not self.profile_breakdown:
            raise ValueError("Detailed attention profiling requires breakdown enabled")
        if self.profile_expert_breakdown and not (self.profile_breakdown and config.get("lingbot_v100_native_shared_activation", False)):
            raise ValueError("Detailed expert profiling requires Phase 43 with breakdown enabled")
        self.broadcast_modulation = config.get("lingbot_broadcast_modulation", False)
        self.probe_compact_modulation = config.get("lingbot_probe_compact_modulation", False)
        self.compact_modulation = config.get("lingbot_compact_modulation", False)
        if self.broadcast_modulation and not (config.get("cpu_offload", False) and config.get("lingbot_video_reference_offload", False)):
            raise ValueError("Broadcast modulation pilot requires reference CPU block offload")
        self.breakdown_events = []
        self.breakdown_start = None
        if self.profile_breakdown and not self.profile_components:
            raise ValueError("LingBot breakdown requires component profiling")
        self.attention_layout = config.get("lingbot_attention_layout", "auto")
        self.probe_attention = config.get("lingbot_probe_attention", False)
        self.attention_probed = False
        self.sparsity_probe = None
        if config.get("lingbot_attention_sparsity_path"):
            from lightx2v.models.networks.lingbot_video.infer.attention_sparsity import AttentionSparsityProbe

            self.sparsity_probe = AttentionSparsityProbe(config["lingbot_attention_sparsity_path"], config.get("lingbot_attention_sparsity_variant"))
        self.attention_capture_path = config.get("lingbot_attention_capture_path")
        self.attention_captured = False
        self.capture_eager_attention = config.get("lingbot_capture_eager_attention", False)
        if self.capture_eager_attention and (not self.attention_capture_path or self.probe_attention):
            raise ValueError("Eager attention capture requires a capture path and no probe")
        self.qkv_capture_path = config.get("lingbot_qkv_capture_path")
        self.qkv_captured = False
        self.moe_capture_path = config.get("lingbot_moe_capture_path")
        self.moe_captured = False
        self.fused_qkv = config.get("lingbot_v100_fused_qkv", False)
        self.fused_qkv_calls = 0
        self.graph_attention = config.get("lingbot_v100_graph_attention", False)
        self.attention_graph = None
        self.graph_attention_calls = 0
        if self.fused_qkv and (not config.get("lingbot_video_reference_offload", False) or self.qkv_capture_path):
            raise ValueError("Fused QKV requires merged reference weights without capture")
        self.native_moe_combine = None
        self.native_moe_combine_calls = 0
        if config.get("lingbot_v100_native_moe_combine", False):
            if (
                self.compute_dtype != torch.float16
                or self.hidden_size != 2048
                or self.top_k != 8
                or config.get("moe_backend") not in {"torch_expert_loop", "torch_expert_bulk"}
                or not config.get("cpu_offload", False)
                or not config.get("lingbot_video_reference_offload", False)
                or not torch.cuda.is_available()
                or torch.cuda.get_device_capability() != (7, 0)
            ):
                raise ValueError("Native LingBot combine requires eager SM70 FP16 reference expert-loop or bulk inference with hidden=2048, top-k=8")
            from lightx2v.models.networks.lingbot_video.infer.v100_moe_combine import NativeCombine

            self.native_moe_combine = NativeCombine()
        self.native_moe_activation = None
        self.native_moe_activation_lut = config.get("lingbot_v100_native_moe_activation_lut", False)
        if self.native_moe_activation_lut and not (config.get("lingbot_v100_native_moe_activation", False) and config.get("lingbot_v100_native_router_groups", False)):
            raise ValueError("Native LUT activation requires Phase 41")
        if config.get("lingbot_v100_native_moe_activation", False):
            if self.native_moe_combine is None or not config.get("lingbot_v100_native_rms_full", False):
                raise ValueError("Native expert activation requires Phase 38 reference inference")
            if self.native_moe_activation_lut:
                from lightx2v.models.networks.lingbot_video.infer.v100_moe_activation_lut import NativeMoELUTActivation

                self.native_moe_activation = NativeMoELUTActivation()
            else:
                from lightx2v.models.networks.lingbot_video.infer.v100_moe_activation import NativeMoEActivation

                self.native_moe_activation = NativeMoEActivation()
        self.native_shared_activation = config.get("lingbot_v100_native_shared_activation", False)
        self.native_shared_activation_calls = 0
        if self.native_shared_activation and not self.native_moe_activation_lut:
            raise ValueError("Native shared expert activation requires Phase 42")
        self.native_moe_dispatch = None
        if config.get("lingbot_v100_native_moe_dispatch", False):
            if self.native_moe_activation is None or self.num_experts != 128:
                raise ValueError("Native dispatch requires Phase 39 with 128 experts")
            from lightx2v.models.networks.lingbot_video.infer.v100_moe_dispatch import NativeMoEDispatch

            self.native_moe_dispatch = NativeMoEDispatch()
        self.concurrent_moe_experts = None
        expert_streams = config.get("lingbot_v100_moe_expert_streams", 1)
        use_parent = config.get("lingbot_v100_moe_parent_stream", False)
        if use_parent and expert_streams != 2:
            raise ValueError("Parent-stream expert execution requires two streams")
        if expert_streams != 1:
            if expert_streams not in (2, 4) or self.native_moe_dispatch is None or not self.native_moe_activation_lut or config.get("moe_backend") != "torch_expert_loop":
                raise ValueError("Concurrent experts require native SM70 dispatch/LUT and the split expert loop")
            from lightx2v.models.networks.lingbot_video.infer.v100_moe_streams import ConcurrentMoEExperts

            self.concurrent_moe_experts = ConcurrentMoEExperts(expert_streams, use_parent=use_parent)
        self.native_router_groups = None
        if config.get("lingbot_v100_native_router_groups", False):
            if self.native_moe_dispatch is None or self.n_group != 4 or self.topk_group != 2 or self.score_func != "sigmoid":
                raise ValueError("Native router groups requires Phase 40 with sigmoid, four groups, and two selected groups")
            from lightx2v.models.networks.lingbot_video.infer.v100_router_groups import NativeRouterGroups

            self.native_router_groups = NativeRouterGroups()
        self.native_modulation = None
        if config.get("lingbot_v100_native_modulation", False):
            if not self.compact_modulation or self.native_moe_combine is None:
                raise ValueError("Native modulation requires compact SM70 FP16 reference inference")
            from lightx2v.models.networks.lingbot_video.infer.v100_modulation import NativeModulation

            self.native_modulation = NativeModulation()
        self.native_rms_modulation = None
        if config.get("lingbot_v100_native_rms_modulation", False):
            if self.native_modulation is None:
                raise ValueError("Native RMS modulation requires the Phase 30 SM70 modulation path")
            from lightx2v.models.networks.lingbot_video.infer.v100_rms_modulation import NativeRMSModulation

            self.native_rms_modulation = NativeRMSModulation(
                fused_square=config.get("lingbot_v100_native_rms_square", False),
                fused_variance=config.get("lingbot_v100_native_rms_variance", False),
                full_modulation=config.get("lingbot_v100_native_rms_full", False),
            )
        elif config.get("lingbot_v100_native_rms_square", False):
            raise ValueError("Native RMS square requires native RMS modulation")
        self.external_attention = None
        if self.attention_layout == "auto":
            self._select_default_attention()
        if self.sparsity_probe is not None and (
            self.attention_layout != "external"
            or self.graph_attention
            or self.fused_qkv
            or not self.reference_auto_residency
            or self.reference_resident_cap != 0
            or config.get("enable_cfg", False)
            or int(config["infer_steps"]) != 4
        ):
            raise ValueError("Sparsity probe requires four-step eager non-CFG R0 attention")
        if self.profile_attention_breakdown and (
            self.attention_layout != "external" or self.graph_attention or self.fused_qkv or self.attention_capture_path or self.qkv_capture_path or self.probe_attention
        ):
            raise ValueError("Detailed attention profiling requires eager 1CatRT, separate QKV and no tensor capture")
        if self.capture_eager_attention and (self.attention_layout != "external" or self.graph_attention or self.fused_qkv):
            raise ValueError("Eager attention capture requires the accepted separate-QKV 1CatRT path")
        if self.graph_attention and self.attention_layout != "external":
            raise ValueError("Attention graph requires vendored 1CatRT")
        if self.probe_attention and self.attention_layout != "native":
            raise ValueError("LingBot attention probe requires the native reference layout")
        if self.attention_layout not in {"native", "head_major", "chunk4096", "chunk8192", "external"}:
            raise ValueError("Unsupported LingBot attention layout")
        if (self.probe_attention or self.attention_capture_path or self.attention_layout != "native") and not (
            config.get("cpu_offload", False) and config.get("lingbot_video_reference_offload", False)
        ):
            raise ValueError("LingBot attention layout experiments require reference CPU offload")
        if self.profile_components and not config.get("lingbot_video_reference_offload", False):
            raise ValueError("LingBot component profiling requires reference offload")
        if self.attention_layout == "external" and self.external_attention is None:
            if self.compute_dtype != torch.float16 or self.head_dim != 128:
                raise ValueError("External LingBot attention requires FP16 and head dimension 128")
            if config.get("attn_type", "torch_sdpa") != "torch_sdpa":
                raise ValueError("External LingBot attention requires the torch_sdpa reference configuration")
            # Only the server operator can enable local Python code via its
            # process environment; a request/config cannot name a module.
            spec = environ.get("LINGBOT_EXTERNAL_ATTENTION_ADAPTER", f"{ONECAT_ADAPTER_MODULE}:attention")
            module, sep, name = spec.partition(":")
            if not sep or not module or not name:
                raise ValueError("Set LINGBOT_EXTERNAL_ATTENTION_ADAPTER=module:function for external attention")
            self.external_attention = getattr(import_module(module), name)
            if not callable(self.external_attention):
                raise TypeError("External LingBot attention adapter must be callable")
            logger.info("LingBot external dense attention adapter: {}", spec)
        self.native_qk_norm = None
        if config.get("lingbot_v100_native_qk_norm", False):
            if (
                self.native_rms_modulation is None
                or self.native_rms_modulation.square_call is None
                or self.num_heads != 16
                or self.head_dim != 128
                or self.attention_layout != "external"
                or config.get("rope_type", "torch_complex_rope") != "torch_complex_rope"
            ):
                raise ValueError("Native Q/K norm requires Phase 32 SM70 reference with interleaved complex RoPE")
            from lightx2v.models.networks.lingbot_video.infer.v100_qk_norm import NativeQKNorm

            self.native_qk_norm = NativeQKNorm(
                rope_mode=config.get("lingbot_v100_native_qk_rope_mode"),
                fused_variance=config.get("lingbot_v100_native_rms_variance", False),
                full_rope=config.get("lingbot_v100_native_qk_full", False),
            )
        self.skip_attention_metadata = config.get("lingbot_skip_attention_metadata", False)
        self.skipped_attention_metadata_calls = 0
        if self.skip_attention_metadata and (self.attention_layout != "external" or self.native_rms_modulation is None):
            raise ValueError("Attention metadata bypass requires external dense attention and native RMS modulation")

    def _select_default_attention(self):
        """Prefer the vendored eager 1CatRT adapter on the tested V100 path."""
        self.attention_layout = "native"
        if (
            self.probe_attention
            or (self.attention_capture_path and not self.capture_eager_attention)
            or not self.config.get("cpu_offload", False)
            or not self.config.get("lingbot_video_reference_offload", False)
            or self.config.get("attn_type", "torch_sdpa") != "torch_sdpa"
            or self.compute_dtype != torch.float16
            or self.head_dim != 128
            or not torch.cuda.is_available()
            or torch.cuda.get_device_capability() != (7, 0)
        ):
            return

        self.attention_layout = "chunk4096"
        try:
            adapter = import_module(ONECAT_ADAPTER_MODULE).attention
            if not callable(adapter):
                raise TypeError("1CatRT attention adapter is not callable")
        except (ImportError, OSError, AttributeError, TypeError) as exc:
            logger.warning("LingBot vendored eager 1CatRT unavailable; using chunk4096 SDPA (build with scripts/lingbot_video/build_onecat_attention.sh): {}", exc)
            return

        self.external_attention = adapter
        self.attention_layout = "external"
        logger.info("LingBot default attention: eager 1CatRT (vendored kernel), CUDA Graph disabled")

    def _external_dense_attention(self, q, k, v):
        if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (7, 0):
            raise ValueError("External LingBot attention requires a Volta SM70 CUDA device")
        if q.ndim != 3 or q.shape[-1] != 128 or any(t.shape != q.shape or t.dtype != torch.float16 or t.device != q.device for t in (q, k, v)):
            raise ValueError("External LingBot attention requires equal FP16 Q/K/V [S,H,128] on one device")
        if self.graph_attention:
            if self.attention_graph is None:
                from lightx2v.models.networks.lingbot_video.infer.onecat_adapter import AttentionGraph

                self.attention_graph = AttentionGraph(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0))
            result = self.attention_graph(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0))
            self.graph_attention_calls += 1
        elif self.profile_attention_breakdown:
            result = self.external_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), softmax_scale=1 / sqrt(self.head_dim), causal=False, profile_boundary=self._breakdown_boundary)
        else:
            result = self.external_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), softmax_scale=1 / sqrt(self.head_dim), causal=False)
        if not isinstance(result, torch.Tensor) or result.shape != (1, *q.shape) or result.dtype != q.dtype or result.device != q.device:
            raise ValueError("External LingBot attention returned an invalid BSHD tensor")
        return result.reshape(q.shape[0], -1)

    def _breakdown_boundary(self, next_stage):
        """Record adjacent intervals on the current compute stream, without synchronizing."""
        if not self.profile_breakdown:
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        if self.breakdown_start is not None:
            name, start = self.breakdown_start
            self.breakdown_events.append((name, start, event))
        self.breakdown_start = (next_stage, event) if next_stage is not None else None

    def _log_breakdown(self, tokens, blocks):
        stages = {}
        for name, start, end in self.breakdown_events:
            entry = stages.setdefault(name, {"calls": 0, "seconds": 0.0})
            entry["calls"] += 1
            elapsed_ms = start.elapsed_time(end)
            entry["seconds"] += elapsed_ms / 1000
            if self.profile_attention_breakdown:
                entry.setdefault("per_block_ms", []).append(elapsed_ms)
        logger.info("LingBot breakdown profile: {}", json.dumps({"tokens": tokens, "blocks": blocks, "stages": stages}, sort_keys=True))
        self.breakdown_events.clear()

    def _attention(self, weights, hidden_states, rotary_emb):
        if self.fused_qkv:
            q, k, v = weights.attn.to_qkv.apply(hidden_states).split(self.hidden_size, dim=-1)
            # The accepted native Q/K kernels require contiguous operands;
            # 1CatRT can consume a strided V via its existing BHSD conversion.
            q, k = q.contiguous(), k.contiguous()
            q, k, v = (t.unflatten(-1, (self.num_heads, self.head_dim)) for t in (q, k, v))
            self.fused_qkv_calls += 1
        else:
            q = weights.attn.to_q.apply(hidden_states).unflatten(-1, (self.num_heads, self.head_dim))
            if self.profile_attention_breakdown:
                self._breakdown_boundary("k_projection")
            k = weights.attn.to_k.apply(hidden_states).unflatten(-1, (self.num_heads, self.head_dim))
            if self.profile_attention_breakdown:
                self._breakdown_boundary("v_projection")
            v = weights.attn.to_v.apply(hidden_states).unflatten(-1, (self.num_heads, self.head_dim))
        if self.qkv_capture_path and not self.qkv_captured:
            from lightx2v.models.networks.lingbot_video.infer.qkv_capture import capture_qkv

            capture_qkv(self.qkv_capture_path, weights.attn, hidden_states, q, k, v)
            self.qkv_captured = True

        self._breakdown_boundary("qk_norm_rope")
        if self.native_qk_norm is not None:
            q, k = self.native_qk_norm.apply(weights.attn, q, k, rotary_emb)
        else:
            q, k = weights.attn.rope.apply(
                weights.attn.norm_q.apply(q),
                weights.attn.norm_k.apply(k),
                rotary_emb,
            )
        self._breakdown_boundary("attention_metadata" if self.profile_attention_breakdown else "attention_backend")
        seq_len = q.shape[0]
        # Only the native backend consumes this CUDA tensor. Avoid the
        # pageable CPU-to-CUDA metadata copy on the external dense path.
        if self.skip_attention_metadata:
            self.skipped_attention_metadata_calls += 1
        else:
            cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device=q.device)
        if self.attention_layout == "native":
            hidden_states = weights.attn.calculate.apply(
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_kv=cu_seqlens,
                max_seqlen_q=seq_len,
                max_seqlen_kv=seq_len,
            )
        elif self.attention_layout == "external":
            hidden_states = self._external_dense_attention(q, k, v)
        else:
            hidden_states = dense_attention(q, k, v, self.attention_layout)
        if self.probe_attention and not self.attention_probed:
            self.attention_probed = True
            probe_dense_attention(q, k, v, hidden_states)
        if self.attention_capture_path and not self.attention_captured:
            self.attention_captured = True
            # Diagnostic only: keep production attention untouched and save
            # exact post-RoPE operands for replay in a separate environment.
            torch.cuda.synchronize(q.device)
            torch.save(
                {
                    "q": q.detach().cpu().contiguous(),
                    "k": k.detach().cpu().contiguous(),
                    "v": v.detach().cpu().contiguous(),
                    "reference": hidden_states.detach().cpu().contiguous(),
                },
                self.attention_capture_path,
            )
            logger.info("LingBot attention operands saved: {}", self.attention_capture_path)
        if self.sparsity_probe is not None:
            self.sparsity_probe.observe(q, k, v, hidden_states)
        self._breakdown_boundary("attention_out")
        return weights.attn.to_out.apply(hidden_states.to(dtype=self.compute_dtype))

    def _dense_mlp(self, weights, hidden_states, native_shared=False):
        gate = weights.gate_proj.apply(hidden_states)
        up = weights.up_proj.apply(hidden_states)
        if native_shared and self.profile_expert_breakdown:
            self._breakdown_boundary("shared_activation")
        if native_shared:
            activation = self.native_moe_activation(up, gate)
            self.native_shared_activation_calls += 1
        else:
            activation = F.silu(gate) * up
        if native_shared and self.profile_expert_breakdown:
            self._breakdown_boundary("shared_down")
        return weights.down_proj.apply(activation)

    def _group_limited_topk(self, scores_for_choice):
        seq_len = scores_for_choice.shape[0]
        experts_per_group = self.num_experts // int(self.n_group)
        grouped = scores_for_choice.view(seq_len, int(self.n_group), experts_per_group)
        group_scores = grouped.topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=int(self.topk_group), dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = group_mask.unsqueeze(-1).expand(seq_len, int(self.n_group), experts_per_group).reshape(seq_len, -1)
        masked = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        return torch.topk(masked, k=self.top_k, dim=-1, sorted=False)[1]

    def _route(self, weights, tokens):
        logits = weights.router.weight.apply(tokens.float())
        if self.score_func == "softmax":
            scores = F.softmax(logits, dim=-1)
        else:
            scores = logits.sigmoid()
        if self.native_router_groups is not None:
            top_indices = self.native_router_groups(scores, weights.router.e_score_correction_bias.tensor)
        else:
            scores_for_choice = scores + weights.router.e_score_correction_bias.tensor.unsqueeze(0)
            if self.n_group is not None and int(self.n_group) > 1:
                top_indices = self._group_limited_topk(scores_for_choice)
            else:
                top_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        top_scores = scores.gather(1, top_indices)
        if self.top_k > 1 and self.norm_topk_prob:
            top_scores = top_scores / (top_scores.sum(dim=-1, keepdim=True) + 1e-20)
        top_scores = top_scores * self.route_scale
        return top_indices, top_scores.to(tokens.dtype)

    def _moe(self, weights, hidden_states):
        top_indices, top_scores = self._route(weights, hidden_states)
        self._breakdown_boundary("expert_dispatch" if self.profile_expert_breakdown else "routed_experts")
        if self.native_moe_combine is None:
            output = weights.fused_moe.apply(hidden_states, top_indices, top_scores)
        else:
            output = weights.fused_moe.apply(
                hidden_states,
                top_indices,
                top_scores,
                route_combine=self.native_moe_combine,
                expert_activation=self.native_moe_activation,
                route_dispatch=self.native_moe_dispatch,
                profile_boundary=self._breakdown_boundary if self.profile_expert_breakdown else None,
                expert_runner=self.concurrent_moe_experts,
            )
            self.native_moe_combine_calls += 1
            if self.native_moe_combine_calls == 1:
                logger.info("LingBot native SM70 weighted combine active")
        if self.moe_capture_path and not self.moe_captured:
            capture_routed_moe(self.moe_capture_path, weights.fused_moe, hidden_states, top_indices, top_scores, output)
            self.moe_captured = True
        if getattr(weights, "shared_experts", None) is not None:
            self._breakdown_boundary("shared_projections" if self.profile_expert_breakdown else "shared_experts")
            output = output + self._dense_mlp(weights.shared_experts, hidden_states, native_shared=self.native_shared_activation)
        return output

    def _ffn(self, weights, hidden_states):
        if getattr(weights.ffn, "use_moe", False):
            self._breakdown_boundary("router")
            return self._moe(weights.ffn, hidden_states)
        self._breakdown_boundary("dense_ffn")
        return self._dense_mlp(weights.ffn.dense, hidden_states)

    def infer_block(self, weights, hidden_states, temb6, rotary_emb):
        self._breakdown_boundary("pre_attention_modulation")
        mod = temb6 + weights.scale_shift_table.tensor.squeeze(0)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)
        gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
        scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

        if self.native_rms_modulation is not None:
            attn_in = self.native_rms_modulation.affine(weights.norm1, hidden_states, scale_msa, shift_msa)
        else:
            norm = weights.norm1.apply(hidden_states)
            if self.native_modulation is not None:
                attn_in = self.native_modulation.affine(norm, scale_msa, shift_msa)
            else:
                attn_in = (norm * scale_msa + shift_msa).to(self.compute_dtype)
            del norm
        if self.profile_components:
            attn_start = torch.cuda.Event(enable_timing=True)
            attn_end = torch.cuda.Event(enable_timing=True)
            ffn_start = torch.cuda.Event(enable_timing=True)
            ffn_end = torch.cuda.Event(enable_timing=True)
            attn_start.record()
        self._breakdown_boundary("q_projection" if self.profile_attention_breakdown else "qkv_projection")
        attn_out = self._attention(weights, attn_in, rotary_emb)
        if self.profile_components:
            attn_end.record()
        self._breakdown_boundary("between_attention_ffn")
        if self.native_rms_modulation is not None:
            hidden_states = self.native_rms_modulation.residual(weights.norm_post_attn, attn_out, gate_msa, hidden_states)
        else:
            norm = weights.norm_post_attn.apply(attn_out)
            if self.native_modulation is not None:
                hidden_states = self.native_modulation.residual(norm, gate_msa, hidden_states)
            else:
                hidden_states = hidden_states + (gate_msa * norm).to(hidden_states.dtype)
            del norm

        if self.native_rms_modulation is not None:
            ffn_in = self.native_rms_modulation.affine(weights.norm2, hidden_states, scale_mlp, shift_mlp)
        else:
            norm = weights.norm2.apply(hidden_states)
            if self.native_modulation is not None:
                ffn_in = self.native_modulation.affine(norm, scale_mlp, shift_mlp)
            else:
                ffn_in = (norm * scale_mlp + shift_mlp).to(self.compute_dtype)
            del norm
        if self.profile_components:
            ffn_start.record()
        ffn_out = self._ffn(weights, ffn_in)
        if self.profile_components:
            ffn_end.record()
            self.component_events.append((attn_start, attn_end, ffn_start, ffn_end))
        self._breakdown_boundary("post_ffn_residual")
        if self.native_rms_modulation is not None:
            hidden_states = self.native_rms_modulation.residual(weights.norm_post_ffn, ffn_out, gate_mlp, hidden_states)
        else:
            norm = weights.norm_post_ffn.apply(ffn_out)
            if self.native_modulation is not None:
                hidden_states = self.native_modulation.residual(norm, gate_mlp, hidden_states)
            else:
                hidden_states = hidden_states + (gate_mlp * norm).to(hidden_states.dtype)
            del norm
        self._breakdown_boundary(None)
        return hidden_states

    def release_reference_residents(self):
        if self.attention_graph is not None:
            torch.cuda.synchronize()
            self.attention_graph = None
        if self.reference_resident_blocks or self.reference_packed_storage is not None:
            try:
                torch.cuda.synchronize()
            finally:
                self.reference_resident_blocks.clear()
                self.reference_packed_storage = None
                if self.reference_auto_residency:
                    self.reference_resident_indices = ()
            logger.info("LingBot reference resident blocks released")

    def infer(self, block_weights, pre_infer_out):
        if self.sparsity_probe is not None:
            self.sparsity_probe.begin(pre_infer_out)
        hidden_states = pre_infer_out.hidden_states
        temb6 = pre_infer_out.temb6
        if self.compact_modulation:
            if temb6.shape != (1, 6 * self.hidden_size) or temb6.dtype != torch.float32:
                raise ValueError("Unexpected compact FP32 timestep modulation")
        elif self.broadcast_modulation:
            # Pre-infer expands one timestep embedding over all tokens before
            # its existing GEMM. Verify the actual result before broadcasting;
            # do not assume that changing GEMM shape preserves its rounding.
            if temb6.shape != (hidden_states.shape[0], 6 * self.hidden_size):
                raise ValueError("Unexpected LingBot timestep modulation shape")
            start = perf_counter()
            single_row = temb6[:1]
            if not torch.equal(temb6, single_row.expand_as(temb6)):
                raise RuntimeError("LingBot timestep modulation differs across token rows")
            logger.info(
                "LingBot broadcast modulation active: tokens={}, width={}, dtype={}, verify_s={:.6f}",
                temb6.shape[0],
                temb6.shape[1],
                temb6.dtype,
                perf_counter() - start,
            )
            if self.probe_compact_modulation:
                # A clone owns only one row; a slice would keep the full
                # storage alive via both this view and pre_infer_out.
                single_row = single_row.clone()
                pre_infer_out.temb6 = single_row
                logger.info("LingBot compact modulation storage: bytes={}", single_row.untyped_storage().nbytes())
            temb6 = single_row
        if self.config.get("cpu_offload", False):
            # The synchronous path remains the default; prefetch is opt-in.
            from torch.nn.attention import SDPBackend, sdpa_kernel

            self.component_events.clear()
            self.breakdown_events.clear()
            self.breakdown_start = None
            profile = self.config.get("lingbot_profile_block_staging", False)
            copy_seconds = bind_seconds = compute_seconds = 0.0
            staged_bytes = transferred = resident_hits = 0
            residents = self.reference_resident_blocks
            resident_indices = self.reference_resident_indices
            cpu_blocks = block_weights.cpu_reference_blocks
            layouts = None
            if self.reference_packed and self.reference_packed_storage is None:
                layouts = tuple(packed_layout(weights) for weights in cpu_blocks)
            if (resident_indices or self.reference_prefetch) and not residents and (not self.reference_packed or self.reference_packed_storage is None):
                # In particular, the text encoder has already been offloaded.
                sizes = [layout.nbytes for layout in layouts] if layouts is not None else [sum(t.numel() * t.element_size() for t in weights.values()) for weights in cpu_blocks]
                torch.cuda.empty_cache()
                free_bytes, _ = torch.cuda.mem_get_info(hidden_states.device)
                if self.reference_auto_residency:
                    if (
                        self.attention_layout != "external"
                        or getattr(self.external_attention, "__module__", None) != ONECAT_ADAPTER_MODULE
                        or self.graph_attention
                        or self.fused_qkv
                        or any(self.config.get(key, False) for key in ("enable_cfg", "lingbot_shared_cfg_staging"))
                    ):
                        raise RuntimeError("Automatic residency is only calibrated for eager non-CFG Phase 58")
                    plan = estimate_residency(sizes, self.reference_resident_cap, free_bytes, hidden_states.shape[0])
                    resident_indices = uniform_resident_indices(len(sizes), plan["count"])
                    self.reference_resident_indices = resident_indices
                    logger.info("LingBot automatic residency plan: {}", json.dumps(plan, sort_keys=True))
                    workspace_bytes = plan["workspace_bytes"]
                else:
                    # Existing fixed-count memory preflight remains unchanged.
                    workspace_bytes = (4 if self.compact_modulation else 6) * 2**30
                resident_bytes = sum(sizes[i] for i in resident_indices)
                # Reserve space for the largest streamed block and additional
                # activations/workspace; this is a preflight, not an OOM guarantee.
                streamed_bytes = max((size for i, size in enumerate(sizes) if i not in resident_indices), default=0)
                staging_slots = 2 if self.reference_prefetch else 1
                # Phase 23 measured ~1.9 GiB additional peak usage beyond
                # initial driver usage, residents and two slots. For compact
                # modulation only, 4 GiB provides >2 GiB over that observed
                # workspace; keep the original preflight for other paths.
                if resident_bytes + staging_slots * streamed_bytes + workspace_bytes > free_bytes:
                    raise RuntimeError("Insufficient free VRAM for requested LingBot resident blocks; lower lingbot_reference_resident_blocks")
                logger.info(
                    "LingBot reference residency: count={}, indices={}, resident_GiB={:.3f}, free_GiB={:.3f}",
                    len(resident_indices),
                    list(resident_indices),
                    resident_bytes / 2**30,
                    free_bytes / 2**30,
                )

            if self.reference_packed and self.reference_packed_storage is None:
                self.reference_packed_storage = PackedReferenceStorage(layouts, resident_indices, hidden_states.device, host_slots=2 if self.reference_double_host else 1, raw_copy=self.raw_host_pack)
                if self.reference_double_host:
                    logger.info("LingBot packed reference staging: two pinned blocks, two reusable device slots")
                else:
                    logger.info("LingBot packed reference staging: one pinned block, two reusable device slots")
            prefetch_context = (
                ReferenceBlockPrefetch(cpu_blocks, residents, hidden_states.device, profile, threaded=self.reference_threaded_prefetch, packed=self.reference_packed_storage)
                if self.reference_prefetch
                else nullcontext()
            )
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION), prefetch_context as prefetch:
                for block_idx, cpu_weights in enumerate(cpu_blocks):
                    if self.sparsity_probe is not None:
                        self.sparsity_probe.block = block_idx
                    block = residents.get(block_idx)
                    if block is None:
                        transferred += 1
                        if profile:
                            if prefetch is None:
                                torch.cuda.synchronize(hidden_states.device)
                            staged_bytes += sum(t.numel() * t.element_size() for t in cpu_weights.values())
                            start = perf_counter()
                        block = LingBotVideoBlockWeights(block_idx, self.config)
                        if profile:
                            bind_seconds += perf_counter() - start
                            start = perf_counter()
                        if prefetch is None:
                            device_weights = {name: tensor.to(hidden_states.device) for name, tensor in cpu_weights.items()}
                        else:
                            device_weights = prefetch.take(block_idx)
                        if profile:
                            if prefetch is None:
                                torch.cuda.synchronize(hidden_states.device)
                            copy_seconds += perf_counter() - start
                            start = perf_counter()
                        block.load(device_weights)
                        del device_weights
                        if profile:
                            if prefetch is None:
                                torch.cuda.synchronize(hidden_states.device)
                            else:
                                prefetch.compute_stream.synchronize()
                            bind_seconds += perf_counter() - start
                        if block_idx in resident_indices:
                            residents[block_idx] = block
                    else:
                        resident_hits += 1
                    if prefetch is not None:
                        prefetch.queue_next()
                    if profile:
                        start = perf_counter()
                    hidden_states = self.run_block(block_idx, block, hidden_states, temb6, pre_infer_out.rotary_emb)
                    # Ensure no kernel still reads the ephemeral GPU weights.
                    if prefetch is None:
                        torch.cuda.synchronize(hidden_states.device)
                    else:
                        prefetch.compute_stream.synchronize()
                    if prefetch is not None and self.reference_packed:
                        prefetch.finish(block_idx)
                    if profile:
                        compute_seconds += perf_counter() - start
                    del block
            if self.native_qk_norm is not None:
                logger.info("LingBot native SM70 Q/K norm cumulative calls: {}", self.native_qk_norm.calls)
                if self.native_qk_norm.full_call is not None:
                    logger.info("LingBot native SM70 full Q/K cumulative launches: {}", self.native_qk_norm.full_calls)
                if self.native_qk_norm.variance is not None:
                    logger.info("LingBot native SM70 Q/K variance cumulative calls: {}", self.native_qk_norm.variance.calls)
                if self.native_qk_norm.rope_call is not None:
                    logger.info("LingBot native SM70 Q/K RoPE cumulative calls: {}, mode={}", self.native_qk_norm.rope_calls, self.native_qk_norm.rope_mode)
            if self.fused_qkv:
                logger.info("LingBot fused QKV cumulative calls: {}", self.fused_qkv_calls)
            if self.graph_attention:
                logger.info("LingBot attention graph cumulative calls: {}", self.graph_attention_calls)
            if self.skip_attention_metadata:
                logger.info("LingBot skipped attention metadata cumulative calls: {}", self.skipped_attention_metadata_calls)
            if self.native_rms_modulation is not None:
                logger.info("LingBot native SM70 RMS modulation cumulative calls: {}", self.native_rms_modulation.calls)
                if self.native_rms_modulation.full_call is not None:
                    logger.info("LingBot native SM70 full RMS modulation cumulative calls: {}", self.native_rms_modulation.full_calls)
                if self.native_rms_modulation.variance is not None:
                    logger.info("LingBot native SM70 modulation variance cumulative calls: {}", self.native_rms_modulation.variance.calls)
                if self.native_rms_modulation.square_call is not None:
                    logger.info("LingBot native SM70 RMS square cumulative calls: {}", self.native_rms_modulation.square_calls)
            elif self.native_modulation is not None:
                logger.info("LingBot native SM70 modulation cumulative calls: {}", self.native_modulation.calls)
            if self.native_moe_combine is not None:
                logger.info("LingBot native SM70 weighted combine cumulative calls: {}", self.native_moe_combine_calls)
            if self.concurrent_moe_experts is not None:
                logger.info("LingBot concurrent experts: streams={}, cumulative calls={}", self.concurrent_moe_experts.count, self.concurrent_moe_experts.calls)
                if self.concurrent_moe_experts.use_parent:
                    logger.info("LingBot concurrent experts parent stream cumulative calls: {}", self.concurrent_moe_experts.calls)
            if self.native_moe_activation is not None:
                routed_calls = self.native_moe_activation.calls - self.native_shared_activation_calls
                logger.info("LingBot native SM70 expert activation cumulative calls: {}", routed_calls)
                if self.native_moe_activation_lut:
                    logger.info("LingBot native SM70 LUT activation cumulative calls: {}", routed_calls)
                if self.native_shared_activation:
                    logger.info("LingBot native SM70 shared expert activation cumulative calls: {}", self.native_shared_activation_calls)
            if self.native_moe_dispatch is not None:
                logger.info("LingBot native SM70 expert dispatch cumulative calls: {}", self.native_moe_dispatch.calls)
            if self.native_router_groups is not None:
                logger.info("LingBot native SM70 router groups cumulative calls: {}", self.native_router_groups.calls)
            if self.profile_components:
                logger.info(
                    "LingBot component profile: tokens={}, blocks={}, attention_s={:.3f}, ffn_s={:.3f}",
                    hidden_states.shape[0],
                    len(self.component_events),
                    sum(a.elapsed_time(b) for a, b, _, _ in self.component_events) / 1000,
                    sum(c.elapsed_time(d) for _, _, c, d in self.component_events) / 1000,
                )
                self.component_events.clear()
            if self.profile_breakdown:
                self._log_breakdown(hidden_states.shape[0], len(cpu_blocks))
            if profile:
                logger.info(
                    "LingBot staging profile: blocks={}, transferred={}, resident_hits={}, H2D_GiB={:.3f}, H2D_s={:.3f}, bind_s={:.3f}, compute_s={:.3f}, allocated_GiB={:.3f}, process_peak_GiB={:.3f}, reserved_GiB={:.3f}, process_peak_reserved_GiB={:.3f}",
                    len(cpu_blocks),
                    transferred,
                    resident_hits,
                    staged_bytes / 2**30,
                    copy_seconds,
                    bind_seconds,
                    compute_seconds,
                    torch.cuda.memory_allocated(hidden_states.device) / 2**30,
                    torch.cuda.max_memory_allocated(hidden_states.device) / 2**30,
                    torch.cuda.memory_reserved(hidden_states.device) / 2**30,
                    torch.cuda.max_memory_reserved(hidden_states.device) / 2**30,
                )
            return hidden_states
        for block_idx, block in enumerate(block_weights.blocks):
            hidden_states = self.run_block(block_idx, block, hidden_states, temb6, pre_infer_out.rotary_emb)
        return hidden_states
