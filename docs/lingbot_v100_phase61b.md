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

## Expanded Phase 61B: true fused SM70 W8A16

The updated driver first builds `v100_moe_fused_w8a16.cu` for SM70,
disassembles it, and requires HMMA in both tile specializations. It uses
native CUDA WMMA (FP16 operands, FP32 accumulation): cooperative INT8
tile conversion into shared memory, no global expanded weight matrix,
and one FP32 output-row scale applied before the final FP16 cast.
Short M uses a 32x64 CTA and normal M uses 64x64, both with K tiles of 32.
The output tile reuses operand shared memory after the last CTA barrier.
There is no cuBLAS fallback or global FP32 accumulator for this variant.
ConvRot retains its existing separate activation rotation.

First replay the three authenticated Phase 50 long-video captures with
fresh FP16 and paired bounded channelwise postscale controls for both
unrotated and ConvRot weights. Quantization is identical for each pair.
Report resident/staged median times over five repeats, matched-kernel
numerical error and FP16 deviation, and launch counts. Record SASS and
ptxas resource statistics for the new kernel. Static HMMA evidence is not
a measurement of Tensor Core occupancy or throughput. No performance
gate prevents a finite, repeatable fused candidate from producing videos.

The full-video stage now includes seven configurations (21 videos):
FP16 R18, bounded G32 R18/R36, fused channel INT8 R18/R36 and fused
ConvRot channel INT8 R18/R36. Fused launch counts must equal three times
the number of executed expert activations per pass, and ConvRot must
rotate the dispatch once per block. Compare decoded video quality with
FP16 and decoded hashes between the same format at R18/R36. All are
experimental.

The original command also works if the Phase 50 captures remain at the
original paths. Explicitly specifying `--captures
reference-results/performance-phase50-long-moe-packed-20270101-032314`
is supported. The result folder is now
`performance-phase61b-long-moe-fused-residency-*`.
