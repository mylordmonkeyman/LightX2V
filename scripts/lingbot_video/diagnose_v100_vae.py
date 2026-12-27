"""Run ordinary LingBot inference and compare VAE modes on one identical latent.

Invoke with the same arguments as python -m lightx2v.infer. The requested
output is FP32; additional PNG/MP4 files are written alongside it.
"""

from pathlib import Path

import torch
from PIL import Image
from loguru import logger

from lightx2v.infer import main
from lightx2v.models.runners import runner_factory

build_runner = runner_factory.build_runner


def build_diagnostic_runner(config):
    runner = build_runner(config)
    vae = runner.vae
    decode = vae.decode

    def compare_latent(latents, input_info=None):
        from lightx2v.utils.video_io import save_to_video

        output = Path(input_info.save_result_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        latent_file = output.with_name(output.stem + "-latents.pt")
        torch.save(latents.detach().cpu(), latent_file)
        finite = bool(torch.isfinite(latents).all().item())
        logger.info("Diagnostic latent finite={} shape={}", finite, tuple(latents.shape))
        if not finite:
            raise ValueError("Transformer produced non-finite latents before VAE decode")

        result = None
        for dtype, channels_last, label in (
            (torch.float16, True, "fp16-channels-last"),
            (torch.float16, False, "fp16-contiguous"),
            (torch.float32, True, "fp32-channels-last"),
            (torch.float32, False, "fp32-contiguous"),
        ):
            vae.dtype = dtype
            vae.channels_last = channels_last
            vae.load()  # Reload the original checkpoint, not rounded FP16 weights.
            frames = decode(latents, input_info)
            if not bool(torch.isfinite(frames).all().item()):
                logger.warning("Non-finite VAE output in {}", label)
            pixels = (frames[0].clamp(0, 1) * 255).byte().cpu().numpy()
            Image.fromarray(pixels).save(output.with_name(f"{output.stem}-{label}.png"))
            save_to_video(frames, output.with_name(f"{output.stem}-{label}.mp4"), fps=float(config.get("fps", 24)), method="ffmpeg")
            logger.info("Diagnostic VAE mode complete: {}", label)
            if dtype == torch.float32 and channels_last:
                result = frames
        # The released pipeline uses the Diffusers VAE. Try it as an
        # independent implementation on exactly the same denoised latent.
        try:
            from diffusers import AutoencoderKLWan

            vae_path = config.get("vae_path", str(Path(config["model_path"]) / "vae"))
            official = AutoencoderKLWan.from_pretrained(vae_path, torch_dtype=torch.float32, local_files_only=True).to(latents.device).eval()
            with torch.no_grad():
                z = vae._dit_latent_to_vae(latents).contiguous(memory_format=torch.channels_last_3d)
                decoded = official.decode(z).sample
                frames = ((decoded[0].permute(1, 2, 3, 0).float().cpu() + 1) / 2).clamp(0, 1)
            label = "diffusers-fp32"
            Image.fromarray((frames[0] * 255).byte().numpy()).save(output.with_name(f"{output.stem}-{label}.png"))
            save_to_video(frames, output.with_name(f"{output.stem}-{label}.mp4"), fps=float(config.get("fps", 24)), method="ffmpeg")
            logger.info("Diagnostic VAE mode complete: {}", label)
            del official, decoded, z, frames
        except Exception as error:
            logger.warning("Independent Diffusers VAE comparison unavailable: {}", error)
        return result

    vae.decode = compare_latent
    return runner


if __name__ == "__main__":
    runner_factory.build_runner = build_diagnostic_runner
    main()
