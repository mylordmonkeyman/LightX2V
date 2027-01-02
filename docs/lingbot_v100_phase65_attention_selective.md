# Phase 65: selective attention calibration and independent validation

Phase 64 found substantial variation between heads and layers; aggressive
uniform pooled masks were inaccurate. This phase measures all 48 transformer
blocks, 16 heads and four denoising steps while preserving the dense R0/FP16
generation path. No approximate video is produced.

- Nine calibration generations reuse the original three prompts at 97, 193 and
  289 frames, checking decoded RGB24 against the matched Phase 63 R0 controls.
- Three new prompts (potter, cyclist, aquarium) at 289 frames each get a clean
  dense control and instrumented replay, with exact decoded hashes required.
- Each block/head/step samples three complete video query tiles (128 tokens,
  16 sampled rows per tile). Validation uses different tile positions.
- Rank key tiles by pooled Q/K dot product; retain 10%, 25%, 50% or 75% by
  rank, plus the query tile and all text/mixed key tiles. Measure retained mass
  and renormalized sampled output against a dense FP32 diagnostic reference.
- Freeze eight policies (tile aggregate or worst sampled row relative L2,
  thresholds 0.5%, 1%, 2.5%, 5%) after calibration. Select the lowest ranked
  fraction passing every calibration observation per step/block/head; otherwise
  use dense attention. Evaluate unchanged policies on held-out prompts.

The CSV reports sampled violations and estimated key-dot/value matmul arithmetic
skipped, conservatively assigning all mixed/text query tiles to the dense path.
It is an extrapolation from sampled tiles, not measured kernel speedup, and
excludes scores, ranking, indexing, dispatch overhead and numerical propagation
across layers. A candidate policy needs a real sparse kernel and end-to-end
quality and speed testing before adoption. Held-out prompt validation is at
289 frames only.

Run with the Phase 63 results directory; the script writes a ZIP containing
videos, exact controls, logs, telemetry, JSONL samples, frozen policy JSON,
summary JSON and CSV. A failed sweep also archives completed work.

```bash
/opt/ai/lightx2v-baseline/.venv/bin/python \
  scripts/lingbot_video/benchmark_v100_attention_selective.py \
  --previous reference-results/performance-phase63-residency-efficiency-20270101-235515
```
