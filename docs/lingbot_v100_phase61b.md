# Phase 61B: full-video compressed resident G32

Phase 60B (059efea48a72b90b10fee5e3e1ec825d23923f99, three real long
captures) completed: G32 bounded expert-local conversion is byte-identical
to full-bank G32 conversion, with a 6 MiB rather than 1152 MiB expansion
workspace, and median streamed time 115.02 ms vs FP16 161.81 ms.
Worst relative layer RMSE was 0.584%. Channelwise postscaling including
ConvRot was slower than matched pre-scaling; no fused tile-load/epilogue
kernel was tested. Neither G32 nor higher residency is adopted yet.

Compare Phase 58 FP16 R18, compact G32 R18 and compact G32 R36 on the
same three 97-frame requests. Quantize all 48 CPU banks after the existing
checkpoint and LoRA loading. Keep compressed banks on GPU even for
resident blocks; reuse two expert-local FP16 scratch matrices. Preserve
existing attention, routing, shared experts, VAE and double-host staging.
The existing residency memory preflight and supervisor remain in effect.
R36 is exploratory, not guaranteed to fit. No change to production defaults.

Record cold total and DiT times, DiT less one-time encoding/preparation,
driver peak, transfer coverage and volume, RGB deviation, and videos.
Verify matching quantized decoded hashes between R18 and R36 before
considering the higher residency change equivalent. Quantized output
relative to the FP16 control requires visual review.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python \
  scripts/lingbot_video/benchmark_v100_moe_g32_residency.py \
  --control reference-results/performance-phase58-long-r18-vae-history-20270101-165346 \
  --previous reference-results/performance-phase60b-long-moe-postscale-20270101-210405
```

Open index.html inside performance-phase61b-long-moe-g32-residency-*.
