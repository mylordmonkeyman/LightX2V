import json

import torch
import torch.nn.functional as F
from loguru import logger

from lightx2v.utils.envs import GET_DTYPE


class LingBotVideoPostInfer:
    def __init__(self, config):
        self.config = config
        self.probe_final_modulation = config.get("lingbot_probe_final_modulation", False)
        if self.probe_final_modulation and not config.get("lingbot_compact_modulation", False):
            raise ValueError("Final modulation probe requires compact timestep modulation")
        self.patch_size = tuple(config.get("patch_size", (1, 2, 2)))
        self.out_channels = int(config.get("out_channels", 16))

    def set_scheduler(self, scheduler):
        self.scheduler = scheduler

    def infer(self, weights, hidden_states, pre_infer_out):
        if self.probe_final_modulation:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        final_mod = weights.norm_out_modulation.apply(F.silu(pre_infer_out.temb_input.float()))
        if self.probe_final_modulation:
            end.record()
            end.synchronize()
            full_ms = start.elapsed_time(end)
            # Preserve the original output and test actual production operands.
            # Full row equality is needed before replacing per-token modulation
            # with a broadcast. Shape changes may select different GEMM kernels.
            uniform = torch.equal(final_mod, final_mod[:1].expand_as(final_mod))
            rows = {}
            for count in (1, 8, 16, 32, 64, 128, 256, 512, 1024):
                if count > pre_infer_out.temb_input.shape[0]:
                    continue
                start.record()
                candidate = weights.norm_out_modulation.apply(F.silu(pre_infer_out.temb_input[:count].float()))
                end.record()
                end.synchronize()
                rows[str(count)] = {
                    "exact": candidate.dtype == final_mod.dtype and torch.equal(candidate[:1], final_mod[:1]),
                    "ms": start.elapsed_time(end),
                }
                del candidate
            logger.info(
                "LingBot final modulation probe: {}",
                json.dumps(dict(tokens=final_mod.shape[0], width=final_mod.shape[1], dtype=str(final_mod.dtype), uniform=uniform, full_ms=full_ms, rows=rows)),
            )
        shift, scale = final_mod.chunk(2, dim=-1)
        final_hidden = weights.norm_out.apply(hidden_states) * (1.0 + scale) + shift
        projected = weights.proj_out.apply(final_hidden.to(GET_DTYPE()))
        video_tokens = projected[: pre_infer_out.n_video]

        p_f, p_h, p_w = self.patch_size
        grid_t, grid_h, grid_w = pre_infer_out.grid_t, pre_infer_out.grid_h, pre_infer_out.grid_w
        output = video_tokens.reshape(1, grid_t, grid_h, grid_w, p_f, p_h, p_w, self.out_channels)
        output = output.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(
            1,
            self.out_channels,
            grid_t * p_f,
            grid_h * p_h,
            grid_w * p_w,
        )
        return output
