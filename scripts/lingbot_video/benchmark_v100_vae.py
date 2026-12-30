"""Replay the same captured LingBot latent through isolated VAE decoder variants."""

import argparse
import gc
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import nn

from lightx2v.models.video_encoders.hf.lingbot_video.vae import LingBotVideoWanVAE
from lightx2v.utils.video_io import save_to_video


def fp16_conv_forward(original):
    """Only Conv3d inputs, weights and math use FP16; return FP32 to the model."""
    def convert(value):
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            return value.to(dtype=torch.float16)
        return value

    def forward(*args, **kwargs):
        result = original(*(convert(arg) for arg in args), **{key: convert(value) for key, value in kwargs.items()})
        return result.float()

    return forward


def configure(vae, variant):
    if variant == "fp32-reference":
        return
    # Convert convolution weights only; preserve every coefficient.
    nn.utils.convert_conv3d_weight_memory_format(vae.model, torch.channels_last_3d)
    if variant == "fp16-conv3d":
        count = 0
        for conv in vae.model.decoder.modules():
            if isinstance(conv, nn.Conv3d):
                conv.to(dtype=torch.float16)
                conv.forward = fp16_conv_forward(conv.forward)
                count += 1
        print(f"FP16 decoder Conv3d count={count}", flush=True)
        if not count:
            raise RuntimeError("No Conv3d layers to test")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--latent", required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    latents = torch.load(args.latent, map_location="cpu", weights_only=True)
    if not isinstance(latents, torch.Tensor) or latents.ndim != 5 or not torch.isfinite(latents).all():
        raise ValueError("Expected a finite captured [B,C,T,H,W] latent tensor")
    print(f"GPU={torch.cuda.get_device_name()} latent={tuple(latents.shape)} dtype={latents.dtype} cudnn={torch.backends.cudnn.version()} benchmark={torch.backends.cudnn.benchmark}", flush=True)
    info = SimpleNamespace(task="t2v", save_result_path="", return_result_tensor=True)
    reference = None
    for variant in ("fp32-reference", "fp32-weight-channels-last", "fp16-conv3d"):
        print(f"===== BEGIN {variant} =====", flush=True)
        vae = LingBotVideoWanVAE({
            "model_path": args.model_path,
            "vae_dtype": "FP32",
            "vae_cpu_offload": True,
            "vae_channels_last": True,
            "lingbot_video_reference_offload": True,
        })
        configure(vae, variant)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        result = vae.decode(latents, info)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        finite = bool(torch.isfinite(result).all())
        print(f"variant={variant} decode_seconds={elapsed:.6f} peak_GiB={torch.cuda.max_memory_allocated()/2**30:.3f} shape={tuple(result.shape)} finite={finite}", flush=True)
        if not finite:
            raise RuntimeError("Nonfinite decoded video")
        if reference is None:
            reference = result
        delta = (result - reference).float()
        rms = float(delta.square().mean().sqrt())
        mae = float(delta.abs().mean())
        max_abs = float(delta.abs().max())
        print(f"exact={torch.equal(result, reference)} mean_abs={mae:.8g} max_abs={max_abs:.8g} rms={rms:.8g}", flush=True)
        save_to_video(result, str(out / (variant + ".mp4")), fps=24.0, method="ffmpeg")
        del vae, result, delta
        gc.collect()
        torch.cuda.empty_cache()
        print(f"===== END {variant} SUCCESS =====", flush=True)


if __name__ == "__main__":
    main()
