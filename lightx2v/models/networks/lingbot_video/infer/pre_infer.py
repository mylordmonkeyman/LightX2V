import json
import math

import torch
import torch.nn.functional as F
from loguru import logger

from lightx2v.models.networks.lingbot_video.infer.module_io import LingBotVideoPreInferOutput
from lightx2v.models.networks.lingbot_video.infer.utils import (
    LingBotVideoRotaryEmbedding,
    get_timestep_embedding,
    make_joint_position_ids,
)
from lightx2v.utils.envs import GET_DTYPE


class LingBotVideoPreInfer:
    def __init__(self, config):
        self.config = config
        self.probe_compact_modulation = config.get("lingbot_probe_compact_modulation", False)
        self.compact_modulation = config.get("lingbot_compact_modulation", False)
        if self.compact_modulation and (self.probe_compact_modulation or not config.get("lingbot_broadcast_modulation", False)):
            raise ValueError("Compact modulation requires broadcast modulation without the probe")
        if self.probe_compact_modulation and not config.get("lingbot_broadcast_modulation", False):
            raise ValueError("Compact modulation probe requires broadcast modulation")
        self.patch_size = tuple(config.get("patch_size", (1, 2, 2)))
        self.freq_dim = int(config.get("freq_dim", 256))
        self.rope = LingBotVideoRotaryEmbedding(
            tuple(config.get("axes_dims", (32, 48, 48))),
            tuple(config.get("axes_lens", (4096, 512, 512))),
            float(config.get("rope_theta", 256.0)),
        )

    def set_scheduler(self, scheduler):
        self.scheduler = scheduler

    def _patchify(self, hidden_states):
        if hidden_states.ndim != 5 or hidden_states.shape[0] != 1:
            raise ValueError(f"LingBot-Video expects latent shape [1,C,T,H,W], got {tuple(hidden_states.shape)}")
        batch, channels, frames, height, width = hidden_states.shape
        p_f, p_h, p_w = self.patch_size
        if frames % p_f or height % p_h or width % p_w:
            raise ValueError(f"Latent shape {(frames, height, width)} is not divisible by patch size {self.patch_size}")

        grid_t, grid_h, grid_w = frames // p_f, height // p_h, width // p_w
        patch_tokens = hidden_states.reshape(batch, channels, grid_t, p_f, grid_h, p_h, grid_w, p_w)
        patch_tokens = patch_tokens.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(
            grid_t * grid_h * grid_w,
            math.prod(self.patch_size) * channels,
        )
        return patch_tokens, grid_t, grid_h, grid_w

    def infer(self, weights, hidden_states, encoder_hidden_states):
        patch_tokens, grid_t, grid_h, grid_w = self._patchify(hidden_states)
        bulk_dtype = GET_DTYPE()
        patch_tokens = patch_tokens.to(dtype=bulk_dtype)
        video_tokens = weights.patch_embedder.apply(patch_tokens)

        text_tokens = encoder_hidden_states.squeeze(0).to(dtype=bulk_dtype)
        text_tokens = weights.text_norm.apply(text_tokens)
        text_tokens = weights.text_linear_2.apply(F.silu(weights.text_linear_1.apply(text_tokens)))

        hidden_states = torch.cat([video_tokens, text_tokens], dim=0)
        text_len = text_tokens.shape[0]
        n_video = video_tokens.shape[0]
        rotary_ids = make_joint_position_ids(text_len, grid_t, grid_h, grid_w, hidden_states.device)
        rotary_emb = self.rope(rotary_ids)

        timestep_proj = get_timestep_embedding(
            self.scheduler.current_timestep,
            embedding_dim=self.freq_dim,
            flip_sin_to_cos=True,
            downscale_freq_shift=0,
            scale=1,
        )
        t_emb = weights.time_linear_2.apply(F.silu(weights.time_linear_1.apply(timestep_proj.float())))
        temb_input = t_emb.expand(hidden_states.shape[0], -1).contiguous()
        if self.compact_modulation:
            # Phase 22 verified row zero of this exact 128-row projection
            # against the full projection in all four actual timesteps.
            if temb_input.shape[0] < 128:
                raise ValueError("Compact modulation needs at least 128 tokens")
            temb6 = weights.time_modulation.apply(F.silu(temb_input[:128].float()))[:1].clone()
            logger.info(
                "LingBot compact modulation active: rows=128, tokens={}, width={}, storage_bytes={}",
                temb_input.shape[0],
                temb6.shape[1],
                temb6.untyped_storage().nbytes(),
            )
        else:
            temb6 = weights.time_modulation.apply(F.silu(temb_input.float()))
        if self.probe_compact_modulation:
            # Probe actual timestep data and the production weight/operator.
            # Only row zero will be needed by a later compact implementation.
            # Keep the original full-shape projection for this diagnostic.
            results = {}
            for rows in (1, 8, 16, 32, 64, 128, 256, 512, 1024):
                if rows > temb_input.shape[0]:
                    continue
                candidate = weights.time_modulation.apply(F.silu(temb_input[:rows].float()))
                results[str(rows)] = candidate.dtype == temb6.dtype and torch.equal(candidate[:1], temb6[:1])
                del candidate
            logger.info("LingBot compact modulation probe: {}", json.dumps(results))

        return LingBotVideoPreInferOutput(
            hidden_states=hidden_states,
            rotary_emb=rotary_emb,
            temb6=temb6,
            temb_input=temb_input,
            n_video=n_video,
            grid_t=grid_t,
            grid_h=grid_h,
            grid_w=grid_w,
            latent_shape=tuple(hidden_states.shape),
        )
