# Phase 64 — attention sparsity characterization

The Phase 63 R0 results leave attention as the main bottleneck. This diagnostic
uses the same FP16 streamed R0 model at 832×480 and 97, 193 and 289 frames.
All three original prompts and seeds are retained. No production settings or
attention kernel are changed.

## Method

On the live post-RoPE Q/K/V call, after the usual dense attention has returned,
observe blocks 0, 23 and 47 in all four denoising steps. For each of 16 heads,
select three evenly separated video query tiles and a text query tile, with up
to 16 stratified query rows per 128-token tile. Compute sampled FP32 softmax
against every key. Use actual latent patch-grid coordinates (time, row,
column). Record text mass and the mass within temporal, spatial (Chebyshev),
and joint radii of 1, 4 and 8 patches. Temporal radii are latent patch frames,
not output video frames.

For each sample compare:

- Oracle: rank key tiles by mean probability over sampled queries and retain
  enough whole tiles for 95%, 99%, 99.9% and 99.99% mean mass. This is an
  optimistic offline bound requiring knowledge of dense attention.
- Pooled: rank key tiles by the dot product of full query/tile mean Q and K
  vectors, select the top 10%, 25% and 50% before adding the query's own tile
  and all text tiles. Report the actual union fraction.
- Temporal: retain all text tiles and all key tiles intersecting the temporal
  window of the entire video query tile, using radii 1, 4 and 8. Keep text
  query tiles dense.

Reweight retained probabilities and measure relative L2 output error against
the sampled FP32 dense result. Log the discrepancy between sampled FP32 dense
and the existing FP16 kernel separately. Mean and worst-query retained mass,
tile fraction and actual key fraction are recorded per sample. The probe
never substitutes any experimental output into the denoising path.

The benchmark verifies all nine decoded video hashes against Phase 63.
Its timings include diagnostic overhead and cannot be used as sparse kernel
speed measurements. Tile counts only estimate arithmetic savings. Query
sampling may miss rare attention behavior, especially facial detail and
motion. A subsequent full-video ablation and real SM70 sparse kernel timing
will be needed before any candidate can become a default.

## Run

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python \
  scripts/lingbot_video/benchmark_v100_attention_sparsity.py \
  --previous reference-results/performance-phase63-residency-efficiency-20270101-235515
```

The nine fresh diagnostic generations use a 30-minute per-request watchdog.
The archive contains the instrumented videos, logs, telemetry, 6,912 sampled
head/tile records, per-layer/step and per-head statistics, and a compact
policy-summary.csv. Large raw input captures are avoided by observing tensors
in place and immediately releasing temporary calculations.

```bash
cd /opt/ai/lightx2v-reference/reference-results
python3 -m http.server 8090 --bind "$(tailscale ip -4)"
```
