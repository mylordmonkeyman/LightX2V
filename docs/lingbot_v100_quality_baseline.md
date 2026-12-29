# LingBot-Video V100 quality baseline — 2026-12-29

This is the frozen provisional quality reference for single-V100 performance work. Do not change the sampler, model, precision, prompt, resolution or seed when comparing speed-only improvements. The sample is not a claim of general model quality.

## Reference assets and settings

- Run: `slow-motion-diagnostic`, 2026-12-29 17:48–17:52 UTC. Reference video: `market-leisurely-fixed.mp4` (faststart remux of `market-leisurely.mp4`, no re-encoding). Original archive: `slow-motion-diagnostic.zip`, including the config, prompt and combined log.
- Hardware: Dell Precision Tower 7910, dual Xeon, 121 GiB available system capacity, Tesla V100-PCIE-32GB (sm_70), CUDA device 0; Quadro M2000 excluded. Configured GPU power limit 200 W, persistence enabled. Driver 580.196.07; installed PyTorch 2.10.0+cu126, CUDA 12.6 runtime, Python 3.12 (from prior environment checks). The run did not include a continuous power/temperature recording.
- Base weights: `robbyant/lingbot-video-moe-30b-a3b` at `/var/lib/llama/models/lingbot-video-moe-30b-a3b`; main transformer only, not refiner. Exact Hugging Face snapshot revision/checkpoint hashes were not recorded.
- Distilled adapter: `lightx2v/LightLingBot-Video/lightlingbot_video_moe30b_4steps_rank128_v2.safetensors`, locally under `/var/lib/llama/models/LightLingBot-Video/`. Strength 0.5; merged once in FP32 (336/336 adjustments logged), no step-dependent strength.
- Four inference steps, shift 3.0, CFG disabled (guidance scale 1.0), no negative-prompt conditioning, no explicit distilled sigma override. Seed 20261226. T2V, 832×480, 49 frames at 24 FPS (2.041667 s), H.264 / yuv420p. Latent shape `(1,16,13,60,104)`. The CLI overrides the 288×512 / 17 frame defaults in the saved config.
- FP16 bulk DiT, FP32 sensitive layers and LoRA merge (`DTYPE=FP16`, `SENSITIVE_LAYER_DTYPE=FP32`, `LORA_DTYPE=FP32`). FP32 VAE with channels-last-3d enabled; text encoder and VAE CPU offload. DiT unquantized, 48 CPU-resident blocks, synchronous one-block-at-a-time staging, `torch_sdpa` efficient attention, `torch_expert_loop` MoE, shared CFG staging disabled.
- Reference implementation: GitHub `lingbot-v100-reference` at [10cd217b](https://github.com/mylordmonkeyman/LightX2V/commit/10cd217b704f3bdcdc497854640c4bb4b6f1cd8e) includes the FP32 VAE. The server had an additional uncommitted FP32 CFG/statistics patch observed in the preceding VAE diagnostic; its modified code is inactive when CFG is disabled. Exact server commit and complete environment lockfile were not captured at generation time.
- Exact structured prompt and config (with final newline added): [prompt.json](../configs/lingbot_video/v100_quality_baseline/prompt.json) and [config.json](../configs/lingbot_video/v100_quality_baseline/config.json). Slow backward tracking, two leisurely steps, subtle parallax, background people slow or stationary.

## Measured single-run timings

| Stage | Seconds |
| --- | ---: |
| Load models | 33.382924 |
| Text encoder | 11.423400 |
| DiT step 1 | 59.666912 |
| DiT step 2 | 26.646511 |
| DiT step 3 | 21.767308 |
| DiT step 4 | 29.286942 |
| Total DiT (includes scheduler work) | 137.539066 |
| VAE decoder | 19.405869 |
| Pipeline | 169.364793 |
| End-to-end | **207.672902** |

Warm step mean (steps 2–4): 25.90 s. The first step is an outlier; distinguish load, first-step and warm-step time in future measurements. This is a single sample, not a statistical performance baseline.

## Quality acceptance

Sampled frames show relatively natural lighting, a consistent foreground woman and gentle motion. Some background anatomy imperfections remain. Compared with the previous 4-step, 50%-LoRA, no-CFG market prompt, mean absolute grayscale-proxy (RGB channel-mean) successive-frame difference fell from 16.56 to 9.18 levels (~44.5% reduction). This is a motion proxy, not walking speed or optical flow. Near-edge horizontal luminance-gradient spikes seen in CFG 1.5 clips were not prominent in this clip. The preceding VAE layout test showed mean absolute difference 1.34e-7, max 4.35e-6, with no new seams on the tested image round trip; it does not rule out all VAE defects.

For every speed optimization: compare the same prompt/seed/settings, verify the 49-frame output, inspect foreground identity, motion, edge seams, background anatomy/lighting, and report stage timings and peak GPU memory. Prefer final latent or decoded-pixel parity for changes intended to preserve numerics; container hashes alone do not measure equivalence.

Reference artifact SHA-256 (original archive contents):
- `market-leisurely.mp4`: `e362515209fd0b516473ef1e967c00037e401baeaf7ab6c36385ae9be5c2e413`
- `market-leisurely-fixed.mp4`: `7ca291117f66c7a929ada77d499bdf36a6a933604f8eb33a9edf2ed6a5e8a816`
- `combined.log`: `8f2941545780f309b5ca9faba17fbd7860bdcf30a8d0ce75607f60a614200ea4`

## Reproduce on mdsserver

From the repository root with the working virtualenv and model downloads:

```bash
source /opt/ai/lightx2v-baseline/.venv/bin/activate
sudo nvidia-smi -i 0 -pm 1
sudo nvidia-smi -i 0 -pl 200
export CUDA_VISIBLE_DEVICES=0 DTYPE=FP16 SENSITIVE_LAYER_DTYPE=FP32 LORA_DTYPE=FP32
BASE=configs/lingbot_video/v100_quality_baseline
OUT=reference-results/quality-baseline-repeat
mkdir -p "$OUT"
set -o pipefail
timeout --signal=INT --kill-after=30s 8m python -m lightx2v.infer \
  --model_cls lingbot_video --task t2v \
  --model_path /var/lib/llama/models/lingbot-video-moe-30b-a3b \
  --config_json "$BASE/config.json" --size 480 832 --num_frames 49 \
  --seed 20261226 --prompt "$(cat "$BASE/prompt.json")" \
  --save_result_path "$OUT/market-leisurely.mp4" 2>&1 | tee "$OUT/combined.log"
```

Past hard reboots have not been explained. Keep the 200 W configured limit, supervise runs, retain telemetry, and stop on another unexpected reboot. Do not run long quality sweeps to validate a speed-only change.

## Performance work order

1. Eliminate unnecessary Python expert-weight lookups without changing math.
2. Measure real-block H2D transfer and compute times, then implement opt-in private CPU weight streaming/prefetch and bounded static residency using available VRAM. Retain a synchronous reference path.
3. Evaluate Volta-compatible grouped FP16 MoE GEMMs and compare route outputs before adopting them.
4. Consider a separate premerged checkpoint to reduce startup LoRA merge cost (not per-step cost). Preserve the original checkpoint and exact adapter strength/precision.
