from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from threading import Barrier, Lock
from time import perf_counter

import torch
from lightx2v_platform.base.global_var import AI_DEVICE
from loguru import logger
from safetensors import safe_open

from lightx2v.models.networks.base_model import BaseTransformerModel
from lightx2v.models.networks.lingbot_video.infer.post_infer import LingBotVideoPostInfer
from lightx2v.models.networks.lingbot_video.infer.pre_infer import LingBotVideoPreInfer
from lightx2v.models.networks.lingbot_video.infer.transformer_infer import LingBotVideoTransformerInfer
from lightx2v.models.networks.lingbot_video.weights.post_weights import LingBotVideoPostWeights
from lightx2v.models.networks.lingbot_video.weights.pre_weights import LingBotVideoPreWeights
from lightx2v.models.networks.lingbot_video.weights.transformer_weights import LingBotVideoTransformerWeights
from lightx2v.utils.envs import GET_DTYPE, GET_SENSITIVE_DTYPE


class LingBotVideoTransformerModel(BaseTransformerModel):
    pre_weight_class = LingBotVideoPreWeights
    transformer_weight_class = LingBotVideoTransformerWeights
    post_weight_class = LingBotVideoPostWeights

    def __init__(self, model_path, config, device, lora_path=None, lora_strength=1.0):
        if config.get("seq_parallel", False):
            raise NotImplementedError("LingBot-Video currently supports single-device serial inference only.")
        if config.get("cfg_parallel", False):
            raise NotImplementedError("LingBot-Video uses serial CFG in this LightX2V backend.")
        if config.get("cpu_offload", False):
            if not config.get("lingbot_video_reference_offload", False):
                raise NotImplementedError("Select lingbot_video_reference_offload for synchronous reference offload.")
            if AI_DEVICE != "cuda" or torch.device(device).type != "cpu":
                raise ValueError("Reference offload requires CUDA inference and CPU checkpoint loading.")
            unsupported = (
                "tensor_parallel",
                "parallel",
                "use_compile",
                "lazy_load",
                "dit_disk_streaming",
                "dit_quantized",
                "shared_cpu_weights",
                "cpu_offload_numa",
                "cpu_offload_block_contiguous",
                "dummy_model",
            )
            if any(config.get(name, False) for name in unsupported):
                raise NotImplementedError("Reference offload supports only private, unquantized, eager single-GPU inference.")
            if config.get("attn_type") != "torch_sdpa" or config.get("moe_backend") not in {"torch_expert_loop", "torch_expert_bulk"}:
                raise ValueError("Reference offload requires torch_sdpa and torch_expert_loop or torch_expert_bulk.")
            if lora_path is not None or config.get("lora_mode", "merge") != "merge":
                raise NotImplementedError("Reference offload supports merged LoRA only.")
        super().__init__(model_path, config, device, None, lora_path, lora_strength)
        self.sensitive_layer = {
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
        }
        self._init_infer_class()
        self._init_weights()
        self._init_infer()

    def _load_owned_shard(self, path, unified_dtype, sensitive_layer):
        # Same filtering and dtype selection as the base safetensors loader.
        # copy=True also detaches tensors that need no dtype conversion from
        # the source mmap, allowing the entire shard mapping to be released.
        remove_keys = getattr(self, "remove_keys", [])
        preserve_keys = getattr(self, "preserved_keys", None)
        with safe_open(path, framework="pt", device="cpu") as f:
            return {
                key: f.get_tensor(key).to(
                    dtype=GET_DTYPE() if unified_dtype or all(s not in key for s in sensitive_layer) else GET_SENSITIVE_DTYPE(),
                    copy=True,
                )
                for key in f.keys()
                if not any(remove_key in key for remove_key in remove_keys) and (preserve_keys is None or any(preserve_key in key for preserve_key in preserve_keys))
            }

    def _load_ckpt(self, unified_dtype, sensitive_layer):
        owned = self.config.get("lingbot_owned_checkpoint", False)
        if not self.config.get("lingbot_parallel_checkpoint", False):
            if owned:
                raise ValueError("Owned checkpoint requires parallel CPU reference loading")
            return super()._load_ckpt(unified_dtype, sensitive_layer)
        if not self.cpu_offload or not self.config.get("lingbot_video_reference_offload", False) or self.device.type != "cpu" or self.use_tp or self._checkpoint_metadata is not None:
            raise ValueError("Parallel LingBot checkpoint requires private CPU reference loading without checkpoint metadata")
        files = self._checkpoint_files(self._checkpoint_path(quantized=False))
        if not files or any(not path.endswith(".safetensors") for path in files):
            raise ValueError("Parallel LingBot checkpoint requires safetensors shards")

        def load(path):
            if torch.get_num_threads() != 8:
                raise RuntimeError("Unexpected worker intra-op thread count")
            logger.info("Loading weights from {}", path)
            loader = self._load_owned_shard if owned else self._load_safetensor_to_dict
            return loader(path, unified_dtype, sensitive_layer)

        original_threads = torch.get_num_threads()
        worker_count = min(4, len(files))
        # Set the intra-op team size in each Python worker. Serialize runtime
        # setup and wait for all workers before any weight conversion.
        init_lock = Lock()
        initialized = Barrier(worker_count)

        def init_worker():
            try:
                with init_lock:
                    torch.set_num_threads(8)
                initialized.wait(timeout=30)
            except BaseException:
                initialized.abort()
                raise

        start = perf_counter()
        weight_dict = {}
        try:
            torch.set_num_threads(8)
            with ThreadPoolExecutor(max_workers=worker_count, initializer=init_worker) as pool:
                # Consume in original serial file order, independent of scheduling.
                for weights in pool.map(load, files):
                    overlap = weight_dict.keys() & weights.keys()
                    if overlap:
                        raise ValueError(f"Duplicate checkpoint keys: {sorted(overlap)[:5]}")
                    weight_dict.update(weights)
        finally:
            # Restore before LoRA merge, text encoding or any subsequent work.
            torch.set_num_threads(original_threads)
        restored = torch.get_num_threads()
        if restored != original_threads:
            raise RuntimeError("Checkpoint loader did not restore original CPU threads")
        logger.info(
            "LingBot parallel checkpoint active: files={}, workers={}, threads=8, seconds={:.6f}, peak_rss_MiB={:.3f}, original_threads={}, restored_threads={}",
            len(files),
            worker_count,
            perf_counter() - start,
            getrusage(RUSAGE_SELF).ru_maxrss / 1024,
            original_threads,
            restored,
        )
        if owned:
            # Linux separates anonymous and file-backed resident pages.
            fields = {"VmRSS", "RssAnon", "RssFile", "RssShmem", "VmSwap"}
            status = {key: int(value.split()[0]) for line in Path("/proc/self/status").read_text().splitlines() for key, _, value in [line.partition(":")] if key in fields}
            logger.info(
                "LingBot owned checkpoint active: files={}, rss_kib={}, anon_kib={}, file_kib={}, swap_kib={}", len(files), status["VmRSS"], status["RssAnon"], status["RssFile"], status["VmSwap"]
            )
        return weight_dict

    def _apply_weights(self, weight_dict=None):
        if not self.cpu_offload:
            return super()._apply_weights(weight_dict)

        # Keep the converted (and, if requested, merged) checkpoint in ordinary
        # CPU RAM. Stage immutable blocks independently, avoiding a second
        # pinned host copy or a full CUDA-resident checkpoint.
        source = self.original_weight_dict if weight_dict is None else weight_dict
        blocks = [{} for _ in range(self.config["depth"])]
        non_block = {}
        for name, tensor in source.items():
            if tensor.device.type != "cpu":
                raise ValueError(f"Expected CPU reference weight: {name}")
            if name.startswith("blocks."):
                index = int(name.split(".", 2)[1])
                blocks[index][name] = tensor
            else:
                non_block[name] = tensor.to(AI_DEVICE)
        if not all(blocks):
            raise ValueError("Missing transformer blocks in reference checkpoint")
        if self.config.get("lingbot_v100_fused_qkv", False):
            # Checkpoint weights are [out,in]; MMWeight.load transposes them.
            # Pack after merged LoRA, before staging; keep no second GPU copy.
            for index, block in enumerate(blocks):
                prefix = f"blocks.{index}.attn."
                for suffix in ("weight", "bias"):
                    keys = [prefix + name + "." + suffix for name in ("to_q", "to_k", "to_v")]
                    if suffix == "bias" and not any(key in block for key in keys):
                        continue
                    tensors = [block.pop(key) for key in keys]
                    if any(t.shape != tensors[0].shape or t.dtype != tensors[0].dtype for t in tensors):
                        raise ValueError("Mismatched QKV checkpoint geometry")
                    block[prefix + "to_qkv." + suffix] = torch.cat(tensors, dim=0)
            logger.info("LingBot fused QKV CPU prepack active: {} blocks", len(blocks))
        self.pre_weight.load(non_block)
        self.post_weight.load(non_block)
        self.transformer_weights.cpu_reference_blocks = blocks
        logger.info(
            "LingBot reference: {} CPU-resident blocks, {} staging", len(blocks), "async one-block lookahead" if self.config.get("lingbot_reference_async_prefetch", False) else "synchronous one-block"
        )
        del self.original_weight_dict

    def _init_infer_class(self):
        if self.config.get("feature_caching", "NoCaching") != "NoCaching":
            raise NotImplementedError("LingBot-Video feature caching is not implemented.")
        self.pre_infer_class = LingBotVideoPreInfer
        self.transformer_infer_class = LingBotVideoTransformerInfer
        self.post_infer_class = LingBotVideoPostInfer

    def _init_infer(self):
        self.pre_infer = self.pre_infer_class(self.config)
        self.transformer_infer = self.transformer_infer_class(self.config)
        self.post_infer = self.post_infer_class(self.config)

    def _load_lora_file(self, file_path):
        lora_weights = super()._load_lora_file(file_path)
        return {key.replace(".lora.down.weight", ".lora_down.weight").replace(".lora.up.weight", ".lora_up.weight"): value for key, value in lora_weights.items()}

    @torch.no_grad()
    def _infer_cond_uncond(self, latents_input, prompt_embeds, infer_condition=True):
        self.scheduler.infer_condition = infer_condition
        pre_infer_out = self.pre_infer.infer(
            weights=self.pre_weight,
            hidden_states=latents_input,
            encoder_hidden_states=prompt_embeds,
        )
        hidden_states = self.transformer_infer.infer(
            block_weights=self.transformer_weights,
            pre_infer_out=pre_infer_out,
        )
        return self.post_infer.infer(self.post_weight, hidden_states, pre_infer_out)

    @torch.no_grad()
    def _seq_parallel_pre_process(self, pre_infer_out):
        raise NotImplementedError("LingBot-Video sequence parallel inference is not implemented.")

    @torch.no_grad()
    def _seq_parallel_post_process(self, noise_pred):
        raise NotImplementedError("LingBot-Video sequence parallel inference is not implemented.")

    @torch.no_grad()
    def infer(self, inputs):
        latents_input = self.scheduler.latents
        prompt_embeds = inputs["text_encoder_output"]["prompt_embeds"]

        if self.config.get("enable_cfg", False):
            negative_prompt_embeds = inputs["text_encoder_output"]["negative_prompt_embeds"]
            noise_pred_cond = self._infer_cond_uncond(latents_input, prompt_embeds, infer_condition=True)
            noise_pred_uncond = self._infer_cond_uncond(latents_input, negative_prompt_embeds, infer_condition=False)
            self.scheduler.noise_pred = noise_pred_uncond + self.scheduler.sample_guide_scale * (noise_pred_cond - noise_pred_uncond)
        else:
            self.scheduler.noise_pred = self._infer_cond_uncond(latents_input, prompt_embeds, infer_condition=True)
