# Phase 62: workload-aware FP16 resident block cap (SM70)

Phase 61B completed 21 long videos. The fused INT8 kernels were slower
than matched bounded cuBLAS; G32 R18/R36 differed by only 0.07 s in
median adjusted DiT despite much lower transfers at R36. Retain the
Phase 58 FP16 R18 default. G32 is a prospective low-memory alternative,
not a speed improvement.

Opt in with `configs/lingbot_video/lingbot_video_v100_phase62_auto.json`.
The only setting changed from Phase 58 is
`lingbot_reference_auto_residency: true`. The existing
`lingbot_reference_resident_blocks` is then a cap (0–18).
Disable the new flag to keep the original fixed-count behavior.

After text encoding/offload and pre-infer, before allocating residents
or staging slots, read live free CUDA memory and actual token count.
Use the largest packed block size as a conservative bound on both
resident weights and the two staging slots. Phase 61B's 97-frame FP16
driver peak less the driver use at preflight, resident weights and slots
was approximately 4 GiB. Reserve that component proportionally to
actual tokens relative to 39,615, with the old 4 GiB floor and an
additional 1 GiB modeling allowance. This is an extrapolated bound,
not a guarantee of fitting and not a new driver free-memory stop rule.
It neither searches performance nor changes residency during denoising.
Choose a count at or below the cap, possibly zero, use the existing
uniform distribution and packed double-host staging, and retain it
across passes. Recalculate on the next request after release.

The existing supervisor and legacy static preflight are unchanged.
No automatic OOM retry is attempted inside a mutable diffusion state;
the longer-video VAE peak is independent of resident DiT weights,
which are released before VAE decode. An infeasible R0 plan stops
before allocating staging/resident blocks, with a clear error.

Phase 62 compares fresh FP16 fixed R18 and automatic (cap R18) at 97
frames; fixed R12 and automatic (cap R18) at 193 frames. Three matched
prompts per configuration, 12 videos. Validate original 97-frame
anchors, then require matching decoded RGB24 hashes at each new
length, actual resident/streamed coverage, expert and VAE coverage,
and log the actual plan, timing, VRAM and per-length comparisons.
Longer lengths are not yet calibrated or GPU-tested. The 193-frame
control uses a conservative fixed R12, not an asserted optimal count.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python \
  scripts/lingbot_video/benchmark_v100_auto_residency.py \
  --control reference-results/performance-phase58-long-r18-vae-history-20270101-165346
```

Results: `performance-phase62-auto-residency-*`, with index.html and ZIP.
