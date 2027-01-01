# LingBot V100 performance work

Quality reference: [four-step market baseline](lingbot_v100_quality_baseline.md).

## Phase 1 — expert lookup overhead and staging attribution

The existing `torch_expert_loop` builds tuples of registered weight views every time the relevant properties are accessed. Move the tuple lookups outside the per-expert loop; resolve once per call so slot rebinding or weight replacement still works. The same expert IDs, counts, iteration order, matrix multiplies, activations, and FP32 route combination are retained. No quantization or CFG/sampler changes.

The optional `lingbot_profile_block_staging: true` reports logical bytes transferred and synchronized wall times for CPU→GPU transfers, weight-module construction/binding, and block execution per complete DiT pass. Timing introduces extra synchronizations; use it for attribution, not final speed comparisons. Omit the flag for the normal timing path.

Validation: Python syntax and formatting passed. A synthetic NumPy-backed execution of the exact old/new expert-loop bodies produced identical arrays for unsplit, biased, and split-SwiGLU cases with 128 experts and some empty routes. Property accesses fell from 432 to 4, 400 to 4, and 515 to 5 respectively in those cases. These are mock checks, not CUDA benchmarks. The full pre-commit hook initialization was blocked by GitHub SSL certificate trust; direct Ruff reported only six existing findings in the same unchanged lines of the common MoE file. No GPU runtime available in the development environment.

On the V100 run the quality baseline once with the profiler enabled (copy the config first; do not edit the frozen reference):

```bash
BASE=configs/lingbot_video/v100_quality_baseline
OUT=reference-results/performance-phase1
mkdir -p "$OUT"
python - "$BASE/config.json" "$OUT/config.json" <<'PY'
import json, sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text())
cfg["lingbot_profile_block_staging"] = True
Path(sys.argv[2]).write_text(json.dumps(cfg, indent=2) + "\n")
PY
```

Use the baseline command with `--config_json "$OUT/config.json"` and the same prompt, output shape, seed and power limit. Collect every `LingBot staging profile` line and the usual stage timings. At this stage no speedup has been measured.

Next phase: compare synchronized copy time versus compute time before adding an opt-in reusable GPU staging allocation and/or static resident blocks. Measure actual block byte sizes and preserve weight and activation dtypes, CPU masters, and correct synchronization/lifetime through consecutive requests. Leave capacity for the text encoder and VAE, releasing DiT staging before VAE decode. Do not assume the available VRAM or proposed overlap automatically makes a given residency count safe.

## Phase 1 — V100 result (2026-12-30 UTC)

Same four-step reference settings; 200 W configured. User supplied the staging profile:

| Step | H2D GiB | H2D s | Bind s | Compute s | Infer main s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 55.973 | 12.294 | 0.090 | 10.009 | 22.564 |
| 2 | 55.973 | 12.317 | 0.082 | 9.775 | 22.301 |
| 3 | 55.973 | 13.354 | 0.084 | 9.769 | 23.338 |
| 4 | 55.973 | 12.578 | 0.081 | 9.772 | 22.560 |

Total DiT 90.859 s, end to end 145.465 s versus the quality reference's 137.539 s and 207.673 s. Single-run reductions of 33.9% and 30.0%, respectively; do not attribute the whole gain to the lookup patch because the original reference's first pass was unusually slow and conditions may differ. Warm-step mean 22.73 s vs 25.90 s. H2D total 50.543 s; compute total 39.325 s. The profile indicates that PCIe transfer is the largest measured component (about 56% of DiT). Quality of the phase-1 output has not yet been compared.

## Phase 2 — synchronous resident-block pilot

The LingBot reference path loads raw CPU checkpoint dictionaries into transient `LingBotVideoBlockWeights` objects, unlike the shared event manager's mutable slot schema. This pilot retains selected already-bound immutable blocks, rather than adapting event slots prematurely. It is opt-in via `lingbot_reference_resident_blocks` (default 0); uses the shared uniform placement helper; keeps CPU master dictionaries; preserves execution order, dtype, weights, and MoE backend. Release the cache in a runner finally block prior to VAE decoding, including failures. No async copies yet.

Test 12 of 48 blocks first at the frozen target shape. Average block size from phase 1 is 1.166 GiB; estimated resident payload 14 GiB (actual size is logged). The preflight checks free device memory for the resident payload, largest streamed block, and 6 GiB additional headroom; this is not a peak-memory guarantee. Expected copy count: first pass 48, subsequent passes 36 each, total 156 instead of 192. Expected transfer volume reduction about 42 GiB over four steps (if block sizes are uniform). At phase-1 observed transfer rates this saves roughly 9–10 s before other effects, not a measured improvement. Profile logging reports transferred blocks, resident hits, logical bytes and process-lifetime peak allocated GPU memory. The profile flag remains optional.

Set `lingbot_reference_resident_blocks: 12` in a copied phase-1 config, leaving the saved quality config unchanged. If the preflight rejects this setting or OOM occurs, lower the count (e.g. 8); do not automatically retry or modify the quality reference. Retain power cap and supervise the run given prior unexplained reboots.

Validation: synthetic control-flow tests verified transfer counts for 0/12/48 residents (192/156/48 across four passes), execution order, cache release/rebuild and runner exception cleanup. These checks use mocks, not CUDA; actual peak GPU memory and numerical/visual parity require the next server run. Async event-slot streaming and grouped GEMMs remain subsequent changes.

## Phase 2 — V100 result

Uploaded comparison archive: `lingbot-performance-comparison.zip`. Decoded all 49 frames of the original quality video and both performance outputs to RGB24 (58,705,920 channel values per clip). Phase 1 and phase 2 both match the reference exactly: mean absolute difference 0, maximum difference 0, 100% identical channel values.

| Metric | Quality reference | Phase 1 | Phase 2 |
| --- | ---: | ---: | ---: |
| End-to-end seconds | 207.673 | 145.465 | 137.021 |
| DiT seconds | 137.539 | 90.859 | 82.742 |
| H2D GiB | — | 223.892 | 181.910 |
| H2D seconds | — | 50.543 | 42.163 |
| Compute seconds | — | 39.325 | 39.949 |

Phase 2 transferred 48 blocks on the initial pass and 36 per subsequent pass, exactly as intended. Resident payload 13.993 GiB; process peak allocated 21.983 GiB; resident blocks released before VAE. Phase 2 reduced total time another 5.8% relative to phase 1, or 34.0% relative to the original single-run quality reference. Retain the cold-start caveat above.

## Phase 3 — opt-in one-block lookahead pilot

Enable `lingbot_reference_async_prefetch: true` on the phase-2 configuration (12 resident blocks). The raw dictionary reference path is not compatible with the common mutable weight-module slot manager without a larger adapter change; this focused pilot leaves that integration for later. Copy each next nonresident block into reusable pinned host buffers, enqueue H2D on a dedicated CUDA stream and overlap the transfer with current block execution. One pending GPU dictionary at a time, immutable CPU masters, same module binding and math. Wait for the prior DMA before reusing pinned storage; wait for ready before binding, record compute-stream usage, and synchronize both streams on exit. The VRAM preflight allows two streamed blocks plus the original headroom. No whole-model pinned duplicate, no quantization, no kernel or sampling changes.

Profile interpretation: `LingBot async profile` reports aggregate CPU packing wall time, CUDA-event DMA duration, and exposed ready-wait duration. These overlap with other work and must not be summed as end-to-end latency. In async mode the old staging H2D_s timer measures take/binding-path wall time (including the initial pack), not summed device DMA. Compare total DiT and total time directly. CPU packing may offset DMA overlap; do not assume a speedup. Keep the 200 W cap and the unchanged quality settings.

This pilot is experimental until tested on the V100, including decoded-pixel parity.

Development checks: Python compilation, direct Ruff and diff whitespace checks passed; mocked stream/tensor scheduling verified 48/36/36/36 transfers, ordering and failure cleanup. Full pre-commit initialization again failed GitHub certificate verification. No CUDA hardware in the development workspace; actual DMA overlap, pinned memory use, peak VRAM, speed and parity remain unverified.

## Phase 3 — V100 result

Archive: `lingbot-performance-phase3.zip`, commit `8b5a78c96b1599df619990053d21221364945a35`. GPU log confirms persistence enabled and a 200 W configured power limit. Same frozen 49-frame reference, 12 resident blocks, async prefetch enabled. All 58,705,920 decoded RGB24 channel values match the original quality video exactly (decoded SHA-256 for both: `5fc3f88b0f626571bd87147c07473f6fb0b416ad709a667c0f9dc8a8f85e7616`).

| Step | Transferred blocks | Host pack s | DMA s | Ready wait s | Compute s | Infer main s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 48 | 4.432 | 5.449 | 0.121 | 10.285 | 15.245 |
| 2 | 36 | 2.473 | 4.030 | 0.000 | 9.993 | 12.619 |
| 3 | 36 | 2.229 | 4.042 | 0.000 | 9.982 | 12.347 |
| 4 | 36 | 2.286 | 4.028 | 0.000 | 9.938 | 12.357 |

One pinned host slot 1.166 GiB, process peak allocated GPU memory 23.149 GiB. Total DiT 52.676 s, total generation 107.571 s (load 18.753 s, encoder 10.648 s, VAE 19.596 s). Resident cache released before VAE. Compared with phase 2, 36.3% shorter DiT and 21.5% shorter end-to-end; original single-run reference 137.539 s and 207.673 s respectively (2.61x DiT, 1.93x overall). The four DMA sums are 17.549 s versus 42.163 s synchronous H2D wall time in phase 2, different timing bases. The exposed ready wait is only 0.121 s on the first pass and rounds to zero on subsequent passes. Host packing remains 11.420 s. No further copy optimization is prioritized over measuring the compute split.

## Phase 4 — bulk split SwiGLU pilot and compute breakdown

Baseline remains phase 3. Opt-in `moe_backend: "torch_expert_bulk"` is restricted to unbiased split SwiGLU. It retains the same per-expert GEMMs, counts, routing, FP16 precision, activation function, and FP32 combine. Instead of performing each expert's SiLU/multiply individually, the backend fills full-route value/gate projection buffers, evaluates SwiGLU across all routed rows, then runs the per-expert down projections. This is **not** true grouped GEMM and does not remove the per-expert matrix-multiply launches. Changes to CUDA GEMM output buffers and activation launch geometry can still alter numerics; exact parity must be checked on the GPU. Full-route FP16 projection buffers increase temporary memory; monitor peak allocation.

Optional `lingbot_profile_components: true` records CUDA events around the attention and FFN calls in each streamed block, aggregating per pass. Attention includes projections, normalization, RoPE, attention and output projection. FFN includes router, dispatch, expert compute, shared expert and combine. These are compute-stream elapsed intervals, including possible launch gaps, not exclusive kernel sums. Neither includes outer modulation/residuals or host packing. Compare the old and new backend with the same profile flags, reference inputs, 12 residents, async staging and 200 W cap; preserve the existing default and only accept the new backend after real-device parity/speed checks.

Development checks: Python compilation and diff checks passed, direct Ruff has the same six preexisting findings in fused_moe.py and no findings in changed LingBot files. NumPy-backed execution of the two exact expert-loop bodies with mock FP16 GEMM and activation yielded identical arrays in three 128-expert cases, including empty routes. No real CUDA tests in workspace. Full pre-commit initialization remains blocked by certificate verification.

## Phase 4 — V100 result

Archive `lingbot-performance-phase4.zip`, commit `9e361642a2a136a8003d4af6bf8a4582bdc122f2`. Both videos match all 58,705,920 decoded RGB24 channel values of the frozen quality reference (same decoded SHA-256 as phase 3).

| Metric | Expert loop | Bulk split SwiGLU |
| --- | ---: | ---: |
| End-to-end s | 107.813 | 106.403 |
| Load models s | 19.618 | 17.207 |
| Text encoder s | 10.599 | 11.076 |
| DiT s | 52.420 | 52.497 |
| Attention s | 26.464 | 26.574 |
| FFN s | 9.898 | 9.900 |
| VAE s | 19.537 | 19.714 |
| Peak allocated GiB | 23.149 | 23.149 |

20,896 tokens per layer. Both successful, 200 W configured. Bulk SwiGLU offers no measurable compute gain; retain expert loop for subsequent tests. Attention is 2.67x the FFN cost. Prioritize dense attention and VAE ahead of grouped MoE work.

## Phase 5 — dense attention layout probe

The existing efficient SDPA implementation already uses full FP16 Q/K/V (FP32 sensitive normalization and rotation); modern CUDA FlashAttention kernels are not assumed available on SM70. Rather than approximate attention or change kernel dependencies blindly, probe the actual post-RoPE Q/K/V on the first production layer only. The opt-in `lingbot_probe_attention: true` warms and measures three repetitions each of native layout, contiguous head-major layout, query chunks of 4096 and 8192 rows. All queries attend all keys; no masks, sparsity, altered scaling or reduced context. Timing includes layout conversions and chunk assembly on the compute stream, after synchronizing the device to avoid concurrent staging during the diagnostic. Report median/min/max, finite status and exact/mean/max differences against the production attention output. Return that original output, not a candidate. The enclosing diagnostic generation time includes the probe and is not a fair throughput comparison.

`lingbot_attention_layout` can explicitly select `head_major`, `chunk4096`, or `chunk8192` on a later full run after reviewing the probe; default `native` retains the original registered SDPA path. One-layer exactness does not establish video parity, and measurements without concurrent transfer do not guarantee full-pipeline improvements. Preserve the four-step quality reference and avoid selecting slower or nonidentical candidates automatically.

Development checks: direct Ruff, Python syntax and diff checks passed. Array-backed mock execution of the layout helper verified complete output coverage including the final partial chunk (8201 queries, 71 keys), with maximum absolute difference 5.7e-8 versus unchunked simulated attention; no CUDA performance or numerical claim follows. Full pre-commit initialization again blocked by certificate verification.

## Phase 5 — V100 result

Archive `lingbot-performance-phase5.zip`, commit `9bd0653d19f9a07f9429084fa086a9eaac2087b8`. The returned original video matches all 58,705,920 RGB24 channel values of the quality reference. Real Q/K/V shape (20896,16,128), FP16, strides (2048,128,1). Isolated first-layer median of three timed repetitions after warmup:

| Layout | Median ms | Speed relative to native | Exact against native |
| --- | ---: | ---: | --- |
| native | 124.589 | 1.000x | yes |
| head_major | 125.195 | 0.995x | yes |
| chunk4096 | 117.087 | 1.064x | yes |
| chunk8192 | 121.750 | 1.023x | yes |

All finite; mean and max absolute differences zero for all candidates. 4096-query chunks reduce the isolated attention time by 6.0%; projected saving if repeated at all 192 layer calls is 1.44 s, not a measured end-to-end improvement. Diagnostic DiT 54.330 s, total 109.240 s includes probe overhead; do not compare this directly to phase 4.

## Phase 6 — threaded host packing and full chunk4096 test

Keep phase-3 async staging and the original expert loop. The original async path overlaps H2D with compute but packs the pinned host buffer synchronously before launching the current block (phase 3: 11.420 s aggregate pack wall time). Opt-in `lingbot_reference_threaded_prefetch: true` requires existing async reference prefetch. Submit the next block's pack and DMA to a single worker thread, immediately run the current block, then wait for the worker future and ready event before binding the next block. Preserve the same one pinned host slot, one CUDA copy stream, one pending block, CPU master weights, resident count, and compute math. Worker explicitly sets CUDA device and inference/grad mode. On failure or exit, join/cancel the worker before synchronizing streams and releasing buffers. No whole-model pinned copy. The new `worker_wait_s` timing captures exposed wait for worker packing/enqueue; `ready_wait_s` still measures exposed DMA wait. CPU work and DMA may overlap compute, so component sums are not end-to-end timings.

Compare two runs: chunk4096 with the original synchronous host packing, then chunk4096 with threaded packing; both 12 resident blocks, 200 W, no attention probe, same inputs and profile settings. Compare the first run against phase 4 expert-loop native layout and both against original quality video. The threaded variant may lose some performance to CPU/PCIe contention or scheduling and remains opt-in. No numerical or performance claim until physical V100 runs.

Development checks: direct Ruff, syntax and whitespace passed. Mock stream/tensor tests verified 48/36/36/36 transfers with either mode, ordering, single-slot reuse, actual worker thread selection, worker exception propagation and cleanup on compute exceptions. Full pre-commit hook initialization again blocked by GitHub certificate verification. CUDA execution remains untested in this development workspace.

## Phase 6 — V100 result

Archive `lingbot-performance-phase6.zip`, commit `36a9d672c9dee1bcbee5f6ba8e4b886ed70dceec`.
Both files decode to identical YUV420P SHA256
`e9c094a0c9a896ac4baeb4292313802437d91930ebd099f58134469259ab8fc3`.
Chunk4096 synchronous pack: DiT 51.224 s, total 105.351 s.
Threaded pack: DiT 49.376 s, total 102.516 s (200 W).
Threaded attention 25.461 s across four steps. Attention remains the largest compute target.
Threaded pack remains opt-in. Single run each; timing variance not established.

## Phase 7 — external Volta attention replay

No third-party kernels are installed or activated by LightX2V. Optional config
`lingbot_attention_capture_path` writes the first attention call's actual post-RoPE
Q/K/V and production output (about 327 MiB for the quality reference) as a trusted,
local PyTorch file; the generated output is unaffected. Capture time is not a speed
measurement. The standalone `scripts/lingbot_video/benchmark_v100_attention.py`
runs synthetic 20896 x 16 x 128 FP16 operands or replays a capture. It compares
full noncausal attention with efficient SDPA, reports CUDA-event timing and error,
and supports optional graph replay; run each candidate separately.
The ai-bond backend imports its dense API only when explicitly requested; other
kernels can be tested through a module:function adapter with the dense BSHD
interface. Keep external builds isolated, e.g. an alternate environment or target
directory, and preserve the baseline PyTorch version. Use full-length K/V for
all query chunks. A faster synthetic run alone is insufficient for adoption;
test real inputs and complete four-step video quality with identical settings.
No CUDA execution or extension ABI compatibility has been validated here.

Candidate sources:
- https://github.com/ai-bond/flash-attention-v100
- https://github.com/zhinianqin/flash-attention-v100
- https://github.com/AlexWortega/flash-attn-volta
- https://github.com/1CatAI/1CatRT (SM70 noncausal vision attention is particularly relevant)
- https://github.com/weicj/FlashQLA-SM70-SM75 is linear attention, not a dense replacement.

## Phase 7 — synthetic SM70 replay results (2026-12-30)

User-reported single V100 PCIe 32 GB, configured 200 W, FP16 BSHD shape
(1,20896,16,128), noncausal full-length attention. CUDA 12.9/PyTorch
2.10.0+cu129 in isolated environment unless indicated; no production
attention backend changed.

| Backend | Median ms | Relative RMS vs SDPA | Finite |
| --- | ---: | ---: | --- |
| Native SDPA (cu126) | 124.326 | 0 | yes |
| Chunk4096 (cu126) | 117.857 | 0 | yes |
| Chunk4096 graph (cu126) | 117.554 | 0 | yes |
| Native SDPA (cu129) | 124.622 | 0 | yes |
| Chunk4096 (cu129) | 117.984 | 0 | yes |
| ai-bond | 122.275 | 0.00010199413 | yes |
| ai-bond graph | 122.145 | 0.00010199413 | yes |
| zhinianqin | 181.544 | 0.00038660175 | yes |
| 1CatRT dense | 58.807 | 0.00044316158 | yes |
| 1CatRT dense graph | 58.290 | 0.00044316158 | yes |

ai-bond query chunking (1024–16384) was slower than the unchunked
implementation. MMA_NATIVE returned NaN (308.993 ms); MMA_884 failed to
compile with ambiguous WMMA names. The 1CatRT test used
`csrc/sm70/kernels/vision/dense_flash_attn.cu` at
`547dec64de6f73bc59f0636633664bb7e92a0b03`, isolated shared library with
minimal host compatibility shim, BSHD-to-BHSD Q/K/V conversion included,
no model or kernel code vendored. For S=257 (partial tile), median 0.156 ms,
finite, relative RMS 0.00041432472, max abs 0.00024414062. At S=20896,
max abs 0.000030517578, mean abs 0.0000031685349; non-graph peak allocated
0.721 GiB vs SDPA chunk4096 0.496 GiB (benchmark accounting).
1CatRT is 2.01x faster than cu129 chunk4096 on synthetic data.
Projected raw attention saving across 192 calls is 11.36 s; actual pipeline
speed and video quality remain unmeasured. CUDA graph gives little further
benefit in this isolated benchmark. Next: replay actual post-RoPE activations,
then test the frozen video with a separately selected optional backend if
accuracy and licensing permit. The source bears LicenseRef-MITNC-1.0;
review license before distribution or commercial use.

## Phase 8 — actual post-RoPE operands

User-reported real capture, shape (1,20896,16,128), FP16, torch 2.10.0+cu129,
V100. Chunk4096 118.388 ms, exact; external 1CatRT 58.840 ms, finite,
mean absolute error 3.1502481e-05, max absolute error 0.015625, relative RMS
0.00014880711; graph 58.631 ms, identical reported errors. Benchmark peak
allocation 0.496 GiB SDPA versus 0.721 GiB external (graph 0.400 GiB).
Real single-layer attention is 2.012x faster; relative RMS 0.01488%.
This is not an end-to-end generation or decoded-quality result.

## Phase 9 — external dense adapter pilot

Opt-in `lingbot_attention_layout: "external"` on the reference CPU-offload
path; default/native and chunked SDPA remain unchanged. Operator sets
`LINGBOT_EXTERNAL_ATTENTION_ADAPTER=module:function` in the process environment
and puts their trusted locally built module on PYTHONPATH. Config cannot name
arbitrary Python modules. No external kernel is downloaded, bundled, or imported
unless selected. FP16, SM70 and D128 only, equal Q/K/V shapes, full noncausal
attention and standard scale. Adapter must return BSHD tensor on the same device
and dtype, reshaped to the normal projection input. Fail explicitly on invalid
configuration or output; do not silently benchmark a fallback. No graph capture
in the full path. No licensing permission for upstream kernel redistribution
is implied. Test the locally compiled library with the existing cu126 environment
using Phase 8 capture first; if incompatible, stop rather than change the
baseline. Compare same environment, four steps, 12 residents, threaded prefetch,
FP32 sensitive layers, 200 W, same seed/prompt and VAE. Record total, DiT, peak
VRAM and decoded-pixel differences, then visually review the videos; approximate
attention cannot promise bitwise parity. Development checks: Python compilation,
mock adapter shape/scale dispatch and invalid input/output rejection passed;
real GPU integration not yet tested.

## Phase 9 — three-way V100 full video result

Archive `lingbot-performance-phase9-graphs.zip`, 200 W configured and
persistence enabled for all runs, frozen 49-frame market settings, original
cu126 inference environment, 12 residents and threaded prefetch. The external
graph adapter was local, captures the single attention kernel and updates
head-major inputs each call; graph preflight with changed inputs passed,
192 full generation replays, not a full DiT graph.

| Metric | Chunk4096 SDPA | 1CatRT eager | 1CatRT graph |
| --- | ---: | ---: | ---: |
| Load s | 19.994 | 17.652 | 20.644 |
| Text encoder s | 10.587 | 11.084 | 10.408 |
| DiT s | 49.528 | 38.076 | 38.052 |
| Attention component s | 25.522 | 13.890 | 14.007 |
| FFN component s | 10.557 | 10.666 | 10.575 |
| VAE s | 19.582 | 19.615 | 19.470 |
| Total s | 105.561 | 92.101 | 94.437 |
| Peak allocated GiB | 23.149 | 23.149 | 23.468 |

SDPA decoded YUV420P SHA256 matches the frozen original/phase6
`e9c094a0c9a896ac4baeb4292313802437d91930ebd099f58134469259ab8fc3`.
Both external videos decode identically to each other, YUV420P SHA256
`aefb41e74b5461c70cf68a8519bc6694460f99000d1b3b57741eb570b9b2d046`.
All 49 frames of both external variants confirmed equal in decoded RGB24.
Against SDPA, 1CatRT RGB24 MAE 22.8507/255, RMS 34.5849/255, PSNR 17.353 dB,
2.854% identical channel values. Mean absolute grayscale-proxy successive-frame
difference 9.1847 SDPA vs 8.4364 external. Five sampled frames (0,12,24,36,48)
show comparable foreground identity, market composition, lighting and
motion progression, but altered hand positions, people and stall details.
No prominent edge seam in sampled frames; this is not bit-exact or a general
quality validation, and user visual acceptance remains outstanding.

1CatRT eager reduces DiT time 23.1% and same-sweep total 12.75%; compared with
original 207.673 s, total is 2.25x faster. Graph saves only 0.023 s DiT, uses
0.319 GiB more peak allocated VRAM, and has 2.336 s higher total (startup
variation), no measurable benefit in this single trial; prefer eager absent
further evidence. Do not replace exact SDPA default, keep external adapter
opt-in and license separate. Next performance candidate: profile and
benchmark VAE decoder against identical final latents, preserve FP32
reference, evaluate selective convolution precision separately before adopting.

## Phase 10 — same-latent VAE decoder isolation

Optional `lingbot_vae_capture_path` saves final DiT latent before the
unchanged VAE decode, only on the main process. Standalone
`scripts/lingbot_video/benchmark_v100_vae.py` loads that trusted tensor and
compares (1) current FP32 channels-last-input VAE, (2) FP32 with Conv3d
weights also channels-last, (3) same weight layout and decoder Conv3d
weights/inputs/compute FP16 with FP32 output returned to the rest of the
decoder. The latter is a diagnostic mixed-precision approximation, not an
equivalence claim; post-quant convolution, normalization, residual arithmetic
and all other modules remain FP32. One decode per variant, includes CPU
offload and output assembly, excludes model construction and video encoding.
Report raw frame tensor error against the FP32 reference and inspect video
edges, motion and anatomy. No decoder production defaults changed.
Python syntax verified; GPU execution not yet tested.

## Phase 10 — V100 same-latent VAE results

Archive `lingbot-performance-phase10.zip`. One eager 1CatRT full generation
at the frozen settings completed in 93.314 s. The captured latent was decoded
in isolation with the same FP32 VAE reference and two candidates.

| Variant | Decode s | Peak allocated GiB | Raw frame MAE (0–1) | Raw max abs | Raw RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 reference | 19.123 | 7.943 | 0 | 0 | 0 |
| FP32 channels-last weights | 19.526 | 9.119 | 5.347e-8 | 5.305e-6 | 7.509e-8 |
| FP16 decoder Conv3d, FP32 output | 6.618 | 8.093 | 6.963e-5 | 0.005188 | 9.201e-5 |

All variants finite and all four MP4 files 832x480, 49 frames at 24 fps.
The isolated FP32 reference is decoded-RGB24-identical to the original
generation. After H.264 encoding, FP32 channels-last weight and FP16 Conv3d
videos have RGB24 MAE 1.840 and 2.547 (/255), PSNR 38.56 and 37.01 dB
respectively versus FP32 reference; these encoded differences include codec
variation (the raw FP32 layout difference is tiny). Five sampled frames
(0,12,24,36,48) show essentially unchanged composition and no obvious new
edge corruption in the FP16 variant. Single real latent, not general quality
validation. Mixed Conv3d is 2.89x faster for the isolated decode, saves 12.505 s;
projected end-to-end about 80 s, not yet measured in production.

## Phase 11 — default eager attention and optional mixed VAE

User approved eager 1CatRT as the default. Absent an explicit layout,
`lingbot_attention_layout: "auto"` selects the fixed local
`onecat_adapter:attention` for FP16 D128 torch_sdpa SM70 reference block
offload, without graphs. Install the previously built adapter on the
inference environment's Python import path (e.g. its site-packages .pth
entry pointing at the existing trusted build directory); no kernel is
bundled or downloaded. If the import is unavailable, select chunk4096 SDPA
with a warning. Other devices and configurations, or default diagnostics,
retain native attention. An explicit native/chunk4096/external choice wins;
only explicit external mode reads the operator's adapter environment
variable, defaulting to eager if unset. No runtime fallback masks a kernel
execution failure. The frozen quality baseline now explicitly selects native
SDPA to preserve its meaning.

`configs/lingbot_video/lingbot_video_v100_performance.json` is the frozen
quality settings plus auto attention, twelve resident blocks and threaded
prefetch; VAE remains FP32 by default. Optional
`lingbot_vae_fp16_conv3d: true` shares the tested diagnostic conversion,
requires FP32 channels-last SM70 VAE, converts Conv3d weights to channels-last
and only decoder Conv3d weights/inputs to FP16, returning FP32 for subsequent
operations. Post-quant convolution and other VAE layers stay FP32. Compare a
full generation against Phase 9 eager baseline before adopting this option
as default. No change to LoRA, sampling, prompt, or other model settings.

Development checks: changed Python syntax, direct Ruff check/format, JSON
parsing, whitespace and mock dispatch (default eager, explicit graph,
unavailable module fallback, other hardware/dtypes and explicit SDPA) plus
mixed-Conv3d input/output dtype tests passed. Full pre-commit could not
initialize because GitHub hook repository TLS certificate verification failed.
Physical V100 default selection and full mixed VAE integration remain to be tested.

## Phase 12 — vendor the eager 1CatRT kernel

At the user's request, the previously tested upstream dense SM70 source at
`547dec64de6f73bc59f0636633664bb7e92a0b03` is included verbatim under
[third_party/onecatrt](../third_party/onecatrt/README.md). The original
LICENSE, NOTICE, translation and referenced Apache-2.0 text are preserved;
the original LightX2V Apache-2.0 license remains unchanged. Correction:
MITNC-1.0 is not a general noncommercial license; it allows commercial
use and redistribution subject to its exclusion and notice/flow-down
conditions. No NVIDIA binaries or unrelated 1CatRT engine files are vendored.

The local compatibility header and C ABI bridge reproduce the previously
tested standalone build without changes to the kernel. Build once from the
fork with `CUDA_HOME=/usr/local/cuda-12.9 bash scripts/lingbot_video/build_onecat_attention.sh`.
The in-tree eager adapter loads the untracked shared library from
`third_party/onecatrt/build/`; auto mode no longer depends on the old cache,
`PYTHONPATH` override or site-packages .pth file. If the build is missing or
cannot be loaded, auto mode warns and selects chunk4096 SDPA. Explicit native,
chunk4096 and operator-specified external adapters still work.

The original kernel blob SHA-1 and all imported license/notice blob hashes
were verified byte-for-byte against the pinned upstream revision.
This packaging change has not yet been compiled or run on the physical V100;
test with `scripts/lingbot_video/benchmark_v100_attention.py --backend onecat`
before relying on the measured performance.

Phase 11 measured on the user's V100 at the frozen 49-frame, 832x480,
24 fps, four-step, CFG disabled, LoRA strength 0.5 settings (seed 20261226,
slow market prompt). Archive: `lingbot-performance-phase11.zip`.
Eager 1CatRT, 12 resident blocks, threaded prefetch, FP16 decoder Conv3d
with FP32 output: DiT 37.835 s, VAE 7.178 s, total 79.328 s.
This is the reference for the vendored-kernel full generation; the
Phase 11 external-adapter installation procedure is superseded by Phase 12.

## Phase 12 — physical V100 parity (user-supplied excerpt)

The Phase 12 vendored eager 1CatRT and Phase 11 external eager 1CatRT clips
both decoded to RGB24 SHA-256
`1365e963baa532486b20acd6b3adabd1f8a6d45248f06c02f97472d46900221d`.
This is exact decoded-pixel parity for the frozen 49-frame workload.
The full Phase 12 log was not available to the implementation workspace;
do not attribute the Phase 11 timings above to Phase 12. The Phase 13
launcher reads the original Phase 12 log directly on mdsserver and includes
its stage timings in the next summary.

## Phase 13 — measured residency comparison (pending completed V100 runs)

**Historical initial monitor policy:** the runtime free-memory cutoff and its
additional admission margin described below were removed after Phase 13A.
See the current policy at the end of this section.

The production resident selection, uniform placement, original 6 GiB
workspace guard, attention, MoE, VAE, sampling and quality defaults are
unchanged. The existing opt-in block staging profile additionally reports
current and process-peak CUDA allocator reservation. Driver-wide usage,
power, persistence and temperature are sampled approximately once per
second in a separate JSONL trace. Sampled driver peak is a lower bound on
true instantaneous peak; allocated and reserved memory are not additive.

The single-run launcher `scripts/lingbot_video/benchmark_v100_residency.py`
copies the actual Phase 12 config and exact logged request. It validates
the expected source settings and reference decoded hash, sets both profile
flags consistently, requires eager vendored 1CatRT and mixed VAE log
markers, checks four DiT timings and expected H2D block counts, and
requires 832x480/49-frame/24fps H.264/yuv420p decoded RGB24 parity.
It writes a fresh config, exact request, combined log, telemetry and
summary plus faststart video in a timestamped directory and ZIP.

Use one supervised invocation at a time from the server worktree:

```bash
cd /opt/ai/lightx2v-reference
source /opt/ai/lightx2v-baseline/.venv/bin/activate
test -s third_party/onecatrt/build/libonecat_dense.so ||
    CUDA_HOME=/usr/local/cuda-12.9 bash scripts/lingbot_video/build_onecat_attention.sh
python scripts/lingbot_video/benchmark_v100_residency.py --resident 12
```

Inspect the resulting summary, telemetry and video before attempting the
next count. Substitute the actual printed summary path:

```bash
python scripts/lingbot_video/benchmark_v100_residency.py --resident 14 \
  --previous reference-results/<actual-r12-directory>/summary.json
```

Then try 16 only if 14 passed, and 18 only if 16 passed with adequate
reserve. Each candidate requires an accepted preceding count from the
same boot, GPU, commit, CPU affinity, request and profile configuration.
The measured driver/allocator peak plus a rounded-up 1200 MiB per
additional block plus a 2 GiB margin must fit. The original in-process
guard remains authoritative. The launcher checks the configured 200 W
limit, idle GPU and absence of competing compute processes, and stops
its own inference process group on timeout, observed foreign compute
processes, an observed 2 GiB free-memory breach, temperature at or above
85 C, monitoring failure or interruption. It never kills foreign jobs
or retries. These conservative thresholds are pilot operational choices,
not assurances against OOM, transient thermal/power spikes or reboots.
If a hard reboot occurs, stop and inspect before restarting; an
interrupted run cannot produce an accepted summary.

Expected block transfers (first pass, subsequent three passes):
12: 48/36/36/36; 14: 48/34/34/34; 16: 48/32/32/32;
18: 48/30/30/30. The corresponding theoretical transfer savings versus
12 residents are approximately 7, 14 and 21 GiB, not measured latency
reductions. Choose the fastest safe count rather than the maximum.
After identifying a promising count, use matched `--timing-only` runs
with the same sequential gate if additional timing confirmation is
needed. GPU topology, CPU topology and NUMA capacity are collected for
a later matched affinity experiment; no new NUMA policy is forced.
Keep the default config at 12 pending actual measurements.

Development validation: Python compilation, Ruff 0.11.0 lint/format and
CPU-only harness tests (request/config isolation, previous-result
identity and memory gates, profile parsing, monitored cleanup). Full
pre-commit initialization blocked by external GitHub TLS certificate
verification in the development environment; only the relevant files
were available via the GitHub connector, not a complete local checkout.
No physical V100 available here. No Phase 13 speed or peak-memory result
claimed yet.

### Phase 13A — interrupted 12-resident control (2026-12-30)

The supplied log shows three completed denoising passes; the supervisor
interrupted the fourth while waiting for prefetch, before VAE decode.
Process peak allocated through step 3 was 23.149 GiB, reserved peak
28.236 GiB. The observed driver peak was 31,778/32,768 MiB (990 MiB free,
53 C, 185.13 W). The preceding sample was 29,354 MiB used. This is a
supervisor abort, not a reported CUDA OOM. Whether the high sample would
have resolved naturally is unknown. The GPU was idle after cleanup.
The partial DiT/total timing is not a completed-video benchmark.

Even the step-3 reserved peak plus two 1200 MiB blocks and 2048 MiB
margin exceeds the device capacity. Do not try 14 or higher with the
present evidence. The existing production guard, candidate admission
margin and immediate <2 GiB stop remain unchanged by default.

For an explicitly requested supervised 12-resident diagnostic only,
`--allow-control-transient-pressure` permits up to two consecutive samples
below 2 GiB, aborts at the third or immediately below 768 MiB, and logs
each allowed sample. This does not prove that a low sample was allocator
cache rather than an actively needed allocation. The sampling threshold
is not a guarantee against OOM or hardware instability. The measured
peak remains in the report and is used without discounting it when
gating higher counts. No automated retry. Prefer the packed/reusable
staging investigation over increasing residency if pressure persists.

### Phase 13A follow-up — remove arbitrary free-VRAM cutoff

The runtime 2 GiB cutoff and its subsequent 768 MiB control-only exception
were removed at the user's request. No Phase 13 optimization establishes
a need for a fixed amount of unused driver-reported VRAM during inference;
the caching allocator can reserve memory for reuse. The launcher records
the full telemetry trace and minimum observed driver free memory without
aborting at a particular free-memory value. The original in-process
6 GiB workspace preflight calculation is unchanged, as are the idle-GPU,
200 W power cap, 85 C, competition, timeout, exit-status and parity checks.

The additional arbitrary 2 GiB admission margin is removed as well.
For a higher resident count, require the preceding accepted result and
compare its measured driver/reserved peak plus the estimated incremental
resident payload with physical capacity. This remains a conservative
planning estimate, not a runtime free-memory cutoff or a guarantee that
a candidate fits; the original production preflight still applies.
A genuine CUDA OOM or failed inference ends the run and is not retried.

Run the control with the normal invocation, without any override:

```bash
python scripts/lingbot_video/benchmark_v100_residency.py --resident 12
```

CPU-only regression coverage includes a supervised mock run reporting
990 MiB, 68 MiB and zero MiB free, preserving all samples without a memory
abort; the 85 C termination check still stops the owned process. The
admission gate still rejects a projected capacity overrun, but no longer
requires a fixed extra 2 GiB. Actual GPU validation remains pending.

## Phase 13A — successful control (2026-12-30)

Archive `performance-phase13-r12-profile-20261230-184934.zip`, commit
`21f0806a3f410dc3b45e6e136423d8eb5702116f`. Configured 200 W, temperature
maximum 57 C. Verified archived video independently: 832x480, 49 frames,
24 fps, yuv420p, exact decoded RGB24 SHA-256
`1365e963baa532486b20acd6b3adabd1f8a6d45248f06c02f97472d46900221d`.

| Metric | Phase 12 (original log) | Phase 13A (12 resident) |
| --- | ---: | ---: |
| Load models s | 18.038 | 15.898 |
| Encoder s | 10.096 | 10.527 |
| DiT s | 37.919 | 37.627 |
| VAE s | 7.205 | 7.127 |
| Total s | 78.970 | 76.905 |

Phase 13A passes 11.751 / 8.589 / 8.606 / 8.565 s. Transfer counts
48/36/36/36; 181.910 GiB logical payload, 9.695 s host pack,
18.047 s event DMA, 7.426 s ready wait and 8.562 s staging take wall
time (overlapping metrics, not additive). Attention 13.793 s, FFN
10.664 s. Single-run times, no measured material speedup from the
monitor change. Live allocated at the end of each pass is 15.457 /
15.467 / 15.472 / 15.472 GiB, process peak allocated 23.149 GiB.
In contrast, allocator reservation rises 23.287 / 25.869 / 28.236 /
30.604 GiB across the four passes. Driver sampled peak 31,784 MiB of
32,768, minimum free 984 MiB. These samples do not prove the exact cause
of allocator growth, but motivate reusable storage. The measured peak
plus two additional resident blocks exceeds physical capacity, so defer
14+ residency and retain 12 for the packed staging pilot.

## Phase 14 — opt-in packed reference staging pilot

This is a raw-dictionary pilot, not the common persistent pinned CPU
checkpoint loader (which does not support this mixed-precision, merged
LoRA reference path). Reuse common BlockLayout and BlockBuffer for
aligned typed views; plan flat byte spans from the original checkpoint
tensor metadata, restore original dense strides, reject non-dense or
overlapping source tensors, keep all CPU masters unchanged. Allocate
one pinned host block and two reusable CUDA byte slots across all DiT
passes; each resident block receives a separate independent allocation.
Pack host views using the existing worker, transfer one bulk byte range
per block, fence host reuse on previous DMA, and gate slot overwrite by
compute-finished events. Keep the existing block-level synchronization
and binding/compute order for this first pilot. Release both allocations
and resident blocks in the existing DiT cleanup, before VAE. The
preflight uses actual packed layout sizes, including alignment padding,
and retains the original 6 GiB workspace budget. No changes to
sampling, mixed VAE, attention, MoE math, or default offload mode.
No full-model pinned duplicate and no CUDA Graphs.

On mdsserver, with the same environment and 200 W power cap, first run
the small real SM70 test. It exercises mixed FP16/FP32 and dense transpose
layouts, resident and streamed paths, four passes, values/strides,
stable slot storage and exception cleanup:

```bash
cd /opt/ai/lightx2v-reference
source /opt/ai/lightx2v-baseline/.venv/bin/activate
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD"
sudo nvidia-smi -i 0 -pm 1
sudo nvidia-smi -i 0 -pl 200
python scripts/lingbot_video/test_v100_packed_staging.py
python scripts/lingbot_video/benchmark_v100_residency.py --resident 12 --packed
```

Run sequentially, only if no other GPU workloads, and stop on failure.
The benchmark asserts the actual packed backend and exact frozen decoded
hash; compare its four pass reserved/allocated/driver peaks, host pack,
DMA, H2D wall time and end-to-end timing against Phase 13A. Archive name
`performance-phase14-r12-profile-*.zip`. The packed option is not default.
No runtime free-VRAM cutoff reintroduced. Before adopting this backend,
measure the real video and test further shapes and repeated requests.
Development validation: Python syntax, Ruff and CPU-only benchmark
harness tests; PyTorch/CUDA absent in the development workspace, so
the new real-device storage test and inference are not yet run.

### Phase 14A — packed staging V100 result (2026-12-30)

Archive `performance-phase14-r12-profile-20261230-213913.zip` (commit
`054cbd96e5b42e7ac59ce57069ec6912cd4f9d37`). Compared both archived
configs and requests: the only config change is the packed staging flag;
requests are identical. Independently decoded the candidate: 832x480,
49 frames, 24fps, yuv420p, RGB24 SHA-256 matches Phase 12/13 exactly.

| Measurement | Phase 13A | Phase 14A |
| --- | ---: | ---: |
| DiT s | 37.627 | 38.071 |
| Total s | 76.905 | 79.177 |
| Exposed staging take s | 8.562 | 7.462 |
| DMA event sum s | 18.047 | 17.482 |
| Host pack sum s | 9.695 | 9.512 |
| Peak allocated GiB | 23.149 | 23.149 |
| Peak reserved GiB | 30.604 | 24.014 |
| Sampled driver peak MiB | 31,784 | 25,222 |
| Minimum sampled driver free MiB | 984 | 7,546 |

Packed transfer counts 48/36/36/36, logical and physical payload
approximately 181.910 GiB; two reusable CUDA slots 2.332 GiB. Reserved
memory across the four passes: 23.291/24.014/24.014/24.014 GiB.
First-pass initialization includes about 1.565 s creating layouts and
buffers; CPU/GPU work overlaps, so component durations cannot be
added. No throughput improvement established from one run, but
reservation growth is effectively bounded and driver peak fell
6,562 MiB (20.65%). This is a memory optimization success, not a
latency win. Peak temperature 57 C and configured power 200 W.

### Phase 14B — packed residency sweep

The recovered memory makes a 14-resident run reasonable. Only benchmark
harness and diary/test changes are needed: the packed inference path
already supports arbitrary positive static residency. Enable `--packed`
with 14/16/18 subject to the existing preceding accepted result and
projected physical-capacity gate; no artificial runtime free-memory
cutoff or new workspace margin. The unchanged inference preflight
still accounts for resident payload, two slots and 6 GiB workspace.

To reuse the accepted 12-resident result, the launcher accepts an
ancestor revision only when the effective Git diff is limited to
this launcher, its CPU harness tests and the performance diary.
All workload, GPU, boot, affinity, profiling and pixel parity
requirements remain. If the machine rebooted or a runtime file changed,
repeat the lower-count control. Run 14 first and assess before 16.
Do not automatically sweep to 18 or make packed staging the default.

```bash
python scripts/lingbot_video/benchmark_v100_residency.py --resident 14 --packed \
  --previous reference-results/performance-phase14-r12-profile-20261230-213913/summary.json
```

Expected H2D block transfers 48/34/34/34 (150 total), saving about
7 GiB versus 12 residents. Projected driver peak from 12 plus two
1200 MiB blocks is 27,622 MiB, before actual allocator dynamics.
Measure real peak and latency; nothing guarantees that higher residency
will improve throughput when overlapping DMA with current compute.

### Phase 14B–D — packed residency sweep completed

Fixed packet-staging implementation and request; archives:
`performance-phase14-r14-profile-20261230-214637.zip`,
`performance-phase14-r16-profile-20261230-215414.zip`,
`performance-phase14-r18-profile-20261230-220102.zip`, commit
`a266550ba97271fed7109a94832254e00632b118`. All accepted and decoded
RGB24 hash identical to Phase 12. Configs differ only in resident
count, requests identical.

| Residents | DiT s | Total s | H2D GiB | Take wall s | Driver peak MiB | Reserved GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 38.071 | 79.177 | 181.910 | 7.462 | 25222 | 24.014 |
| 14 | 36.873 | 76.536 | 174.914 | 6.466 | 27602 | 26.338 |
| 16 | 35.892 | 77.237 | 167.918 | 5.557 | 30002 | 28.682 |
| 18 | 35.404 | 77.135 | 160.922 | 5.136 | 32382 | 31.006 |

18 gives fastest measured DiT but only 386 MiB observed free at
driver peak, and saves 0.488 s DiT over 16. Peak allocated 30.145 GiB,
temperature 58 C at 200 W configured. Recommend 16 for future kernel
experiments on this shape; 18 remains an optional validated workload
setting. No default change yet. Wall-clock variation includes loading
and text encoder, not statistically established. Do not increase
residency further before reducing weight/workspace footprint.

## Phase 15A — real routed expert capture and isolated replay

Before choosing a grouped SM70 kernel, capture the first routed
expert call: exact FP16 input, top-k IDs, routing scales, routed-only
output before shared-expert addition, and three actual expert weight
arrays. Save separately on the host, approximately 1.3 GiB, not in
the results ZIP; no GPU-wide stacking or extra checkpoint. Requires
2 GiB free disk. Capture is opt-in, happens exactly once during the
frozen video, and does not replace any operator. The capture run's
end-to-end timings are diagnostic, not comparable to normal inference.
Use 12 packed residents for this one capture; later kernels should
also be tested on the 16-resident performance target.

`benchmark_v100_moe.py` loads the trusted local capture using
weights-only CPU deserialization, then moves operands to SM70.
Measure five untouched production expert-loop calls after two
warmups, verify exact routed output, inspect all 128 per-expert route
counts, and replay the same reference math with CUDA events around
permutation/gather, gate/up projections, activation, down projection,
and combine. The separate count-copy host measurement starts after
dispatch synchronization, so it does not include the natural
preceding GPU wait. Event sums and instrumented timings are
diagnostics, not exclusive kernel timing nor end-to-end results.
Require exact equality of the instrumented output with capture too.
No grouped kernel/default change in this phase.

```bash
python scripts/lingbot_video/benchmark_v100_residency.py --resident 12 --packed --capture-moe
OUT=$(ls -td reference-results/performance-phase15-r12-profile-*/ | head -1)
OUT=${OUT%/}
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD"
timeout --signal=INT --kill-after=30s 4m python scripts/lingbot_video/benchmark_v100_moe.py \
  "$OUT-moe.pt" --report "$OUT/moe-replay.json" 2>&1 | tee "$OUT/moe-replay.log"
(cd reference-results; zip -u "$(basename "$OUT").zip" "$(basename "$OUT")/moe-replay.json" "$(basename "$OUT")/moe-replay.log")
```

Keep the .pt file on mdsserver for later actual-kernel replay. Upload
only the small ZIP containing the video, logs and report. The next
pilot should select a license-compatible true FP16 grouped path
after reviewing occupancy and measured components. CUDA execution
of capture/replay is pending; local checks cover Python compilation,
benchmark harness CPU tests and lint.

### Phase 15A result — capture/replay validated

Archive `performance-phase15-r12-profile-20261230-220907.zip`,
commit `c65f36a6b8e3d0d22c76bf7f77875c45064e4a33`. Decoded RGB24
SHA256 equals Phase 12; both production and instrumented routed-only
replays are exact. Of 167,168 routes (20,896 tokens, top-8), all 128
experts are active; expert counts range 83–4344, median 1222.5. The
unmodified replay median is 41.694 ms, peak allocated/reserved
4923.896/5060 MiB. Diagnostic events: dispatch 2.039 ms, gate/up
21.833 ms, activation 2.227 ms, down 10.427 ms, combine 8.113 ms.
Event intervals from the instrumented call are not additive to the
untouched median. No sparse-expert skipping opportunity on this call.

### Phase 15B — cuBLAS variable-M grouped pilot (replay only)

Probe the cuBLAS grouped FP16/FP32-accumulation API already loaded by
the PyTorch process, which accepts variable matrix dimensions per
group (CUDA 12.5+ API). Each nonempty expert is a group of one actual
matrix product with its own route count; no padding or replicated
weights. Three grouped calls replace 384 individual projection calls
at the API level for this capture; the library may dispatch more
than three GPU kernels. SM70 support/performance is unverified;
record a failure if the symbol or operation is unavailable rather
than silently substituting another implementation. This is a
capability/performance pilot, not a production backend or a claim
that cuBLAS implements a single persistent grouped kernel.

Keep dispatch, split SwiGLU, FP32 routing reduction, FP16 output
and exact capture unchanged. Include host pointer construction,
route-count copy and all other work in median replay timing, and
measure candidate/baseline allocated and reserved peaks separately.
Record exact match, differing elements, max absolute error and RMSE.
The all-routes projection intermediates may increase peak memory;
do not run with 16 residents yet. A nonexact candidate requires
additional validation, not automatic integration, even if faster.
No new runtime VRAM margin or change to production defaults.

```bash
python scripts/lingbot_video/benchmark_v100_grouped_moe.py \
  reference-results/performance-phase15-r12-profile-20261230-220907-moe.pt \
  --report reference-results/phase15b-grouped.json
```

Use a four-minute external timeout, idle GPU and the existing 200 W
configuration. Replay only; no video or model load. GPU execution
pending. Local lint, compilation and host pointer-layout checks do
not establish CUDA correctness.

### Phase 15B result — reject this grouped implementation

Archive `performance-phase15b-grouped-20261230-221723.zip`, commit
`323ae87d1de0c482730e321330fbd43747c483e1`, actual cuBLAS 12.8.5.
Variable-M grouped GEMM executes on SM70, but the median was
44.679 ms versus 41.502 ms baseline (+7.66% latency). Allocated
peak 4759.521 versus 4842.271 MiB; reserved peak 5590 versus
4896 MiB. Finite but not exact: 18,917,132 of 42,795,008 elements
differ, max absolute error 0.25, RMSE 0.0013823. Do not integrate.
This tests the library's grouped API, not a specialized persistent
SM70 Tensor Core kernel.

### Phase 15C — native fused weighted gather (replay-only pilot)

Retain the existing expert loop. Its combine scatters the
167,168 x 2048 FP16 output to route order, converts it to FP32,
and then computes the weighted sum. For this capture, the
unnecessary full-size FP16 and FP32 intermediates total about
1.91 GiB (exclusive of existing expert output). Replace them in
a standalone replay with a CUDA permutation-inverse kernel and
a weighted gather kernel. Read FP16 half2, multiply/accumulate
in FP32, round only the output to FP16. No atomics; one block per
token. Check four explicit FP32 reduction orders against the
actual captured output rather than presuming cuBLAS BMM parity.
Restrict the pilot to hidden 2048 and top-8. Compare combine-only
and full routed-call medians and peaks, selecting fastest exact
mode first (or fastest finite mode for diagnostic purposes only).
No production path, video or residency change in this phase.

Build via local CUDA toolkit targeting sm_70, no additional
dependencies or model load. Use same-stream scratch allocation
and four-minute external timeout. The local development
environment has no nvcc or GPU; compilation and CUDA numerical
verification are pending on mdsserver.

### Phase 15C result — accept for full-video validation

Archive `performance-phase15c-combine-20261230-222223.zip`, commit
`7acc1c9e368fa197ba122b4dfc3f2393c804a5b5`. Sequential FMA and
sequential mul/add both exactly match all 42,795,008 elements.
Balanced tree and four partial FMA differ and are rejected.
Combine median 8.454 -> 1.181 ms (7.16x); full routed MoE
41.583 -> 34.914 ms (1.191x); full replay peaks allocated
4842.271 -> 2662.134 MiB and reserved 4896 -> 2690 MiB.
These are isolated replay measurements, not whole-video peaks.
CUDA compiled for SM70 with nonfatal architecture/unreachable
diagnostic warnings.

### Phase 15D — opt-in production validation at fixed residency

Reuse the same native source and Python wrapper (mode 0, sequential
FP32 FMA). A keyword-only combine callback on the existing Torch
expert loop preserves its input checks, routing/permutation,
recording, expert projection/activation, and result allocation.
The callback writes directly into that result. Only the LingBot
FP16 SM70 reference-offload path with hidden=2048 and top-8 may opt
in, using `lingbot_v100_native_moe_combine`. The existing default
paths do not load the library or change reduction. Missing library
or an unsupported layout fails explicitly. Load from the fixed
local .so path, not an arbitrary request path. The invocation log
confirms the path actually runs on all four denoising steps.

Build and run with the previously accepted same-count control:
```bash
/usr/local/cuda-12.8/bin/nvcc -O3 -arch=sm_70 -shared -Xcompiler=-fPIC \
 scripts/lingbot_video/v100_moe_combine.cu \
 -o lightx2v/models/networks/lingbot_video/infer/libv100_moe_combine.so
python scripts/lingbot_video/benchmark_v100_residency.py --resident 16 --packed --native-combine \
 --previous reference-results/performance-phase14-r16-profile-20261230-215414/summary.json
```
Compare the exact Phase 12 decoded hash, DiT 35.892 s and driver
peak 30002 MiB from the fixed 16-resident Phase 14 control; record
kernel binary SHA256 and timings. Same 200 W cap, profiling,
request, boot/affinity/GPU checks and residency; no new free-memory
margin. Do not increase residency until the full-video measurement.
GPU execution of the integration is pending; the isolated kernel
is already compiled and validated on the real V100 capture.

### Phase 15D result — accepted full video

Archive `performance-phase15d-r16-profile-20261230-222838.zip`,
commit `20c13e6fade778380f17dda4e423cbdd26088e0d`. Exact decoded
Phase 12 RGB24 hash; 192 native combine calls across four steps.
16-resident DiT 35.234 vs 35.892 s, cumulative FFN 9.004 vs
10.406 s, total 77.408 vs 77.237 s (no demonstrated whole-run
speedup). DiT allocator peak allocated/reserved 26418/26990 MiB
vs 28481/29370 MiB. Whole-run sampled driver peak 29782 vs
30002 MiB; maximum 57 C, 200 W configured. High driver readings
occur late around VAE decoding, indicating the allocator
reservation during DiT is not necessarily the whole-run peak.
Do not infer 2.3 GiB additional whole-run VRAM headroom.

### Phase 15E — same native combine, 18 resident blocks

Advance the native-combine sweep from its accepted 16-resident
run by two blocks, using the original capacity gate, exact
workload/binary hash, same GPU/boot/affinity and launcher-only
revision allowance. Observed driver peak + 2400 MiB is 32182 MiB
versus 32768 MiB physical capacity; this is a planning estimate,
not a guarantee. No new free-memory margin, no change to the
6 GiB model preflight, no change to inference code. Previous
Phase 14 18-resident run was accepted at driver peak 32382 MiB.

```bash
python scripts/lingbot_video/benchmark_v100_residency.py --resident 18 --packed --native-combine \
 --previous reference-results/performance-phase15d-r16-profile-20261230-222838/summary.json
```

Reuse the Phase 15D library, do not rebuild it: the benchmark
verifies its binary SHA256 matches the previous run. Compare to
both Phase 15D 16 and Phase 14 18. Next, separately test explicit
cache release between DiT resident cleanup and VAE decode, with
phase-level driver and PyTorch memory logging. Do not conflate
a cache release with increasing static residency.

### Phase 15E result — accepted 18-resident native combine

Archive `performance-phase15e-r18-profile-20261230-225034.zip`,
commit `fc8055a3d8b9e3f1d3b9cdf0dec6b56fd434cf37`. Pixel-identical
to Phase 12 and 192 native calls confirmed. DiT 34.761 s vs
35.234 s at 16 residents; total 75.678 vs 77.408 s (loading time
also varied). Driver peak 32162 MiB, 606 MiB observed free.
DiT allocator peak allocated/reserved 28807/29370 MiB.
No increase beyond 18 residents recommended yet.

### Phase 15F — trim idle allocator cache before VAE

A same-count A/B on the accepted Phase 15E 18-resident run.
The reference runner already synchronizes and releases its
DiT resident blocks and staging slots before VAE decoding, but
does not explicitly trim the CUDA caching allocator at that
boundary. Opt-in `lingbot_trim_cache_before_vae` synchronizes,
logs driver and allocator memory, calls `torch.cuda.empty_cache()`
once, records its wall time, resets allocator peak counters
for VAE-only measurement, and logs memory after trim and after
decode. The prior DiT peak remains in its existing profile;
whole-run driver telemetry is unchanged. No live tensors are
deleted and no residency, VAE arithmetic or other flags change.
This may reduce cached VRAM carried into decode, but can add
allocator overhead; neither performance nor peak improvement
is assumed. Do not call empty_cache inside the denoising loop.

```bash
python scripts/lingbot_video/benchmark_v100_residency.py --resident 18 --packed --native-combine --trim-vae-cache \
 --previous reference-results/performance-phase15e-r18-profile-20261230-225034/summary.json
```

Compare against Phase 15E with the same CUDA binary, GPU, boot,
affinity, workload and 200 W cap. Validate exact decoded hash
and collect boundary logs plus decoder peak stats. No new
free-memory cutoff or default behavior change.

### Phase 15F result — cache trim accepted

Archive `performance-phase15f-r18-profile-20261230-225738.zip`,
commit `4a4b9fc26f7b477b2933921f5c91cd98eda989b0`. Exact hash;
DiT 34.634 s, VAE 7.279 s, total 78.214 s (load varied).
Driver peak 29812 vs 32162 MiB, minimum sampled free 2956 MiB.
At boundary driver used 29811 -> 685 MiB in 0.166 s; live
allocated 197 MiB unchanged. VAE peak allocated/reserved
8480/10836 MiB. Retain explicit opt-in cache trim for next
tests; no speedup asserted. Whole-run memory now peaks in DiT.

## Phase 16A — double pinned host buffers with real CPU lookahead

Use the same 18-resident native-combine/trim control. A second
pinned host slot alone would not overlap packing and DMA: the
original take waits for its DMA before queueing the next block.
Instead, retain the single worker; after enqueuing the requested
GPU copy it speculatively packs the next nonresident block into
the alternate pinned host slot. Only enqueue its GPU copy when
the main loop requests it, keeping the existing two GPU slots,
one GPU lookahead, resident allocations and compute completion
events unchanged. Per-host-slot copy events guard overwrites;
join worker and synchronize streams before destruction or reuse,
including error paths. Host pinned allocation increases by about
1.166 GiB, no deliberate increase in VRAM. Record speculative
pack counts and host-reuse wait; compare exposed wait/worker wait,
DiT time, driver peak and exact video output. No NUMA binding
change yet; test separately.

```bash
PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 python scripts/lingbot_video/test_v100_packed_staging.py
python scripts/lingbot_video/benchmark_v100_residency.py --resident 18 --packed --native-combine --trim-vae-cache --double-host \
 --previous reference-results/performance-phase15f-r18-profile-20261230-225738/summary.json
```

Smoke test both one and two host slots across four passes,
resident/streamed GPU pointers, exact weights/strides, injected
failure and reuse. Local GPU unavailable; run smoke before the
full video. Keep existing defaults.

### Phase 16A result — accepted double host staging

Archive `performance-phase16a-r18-profile-20261230-235550.zip`,
commit `b834a17c35d906c3b2dd7251f78d08e57fd1ee5c`. Exact decoded
Phase 12 hash. DiT 31.914 s vs 34.634 s (-7.85%); total 77.877
vs 78.214 s (startup varied). Driver peak 29816 vs 29812 MiB,
same DiT allocator peaks. Exposed ready waits 5.583 -> 0.520 s;
worker wait 0.093 -> 0.512 s. Last three steps log zero ready
and worker wait at millisecond precision. Host pinned 2.332 GiB.
All expected speculative packs and cache trim confirmed.
Defer NUMA tuning: GPU transfer latency is mostly hidden now.

## Phase 16B — real QKV projection capture and combined GEMM pilot

With the earlier optimizations validated, target attention-adjacent
work. Capture exactly one real pre-QKV activation, actual merged
weights/biases as used by Default MMWeight, stride-preserving
individual Q/K/V projection outputs before norm/RoPE. Export CPU
tensors separately from ZIP; no GPU stacking, no production math
change. Same accepted 18-resident/trim/double-host workload; this
is a diagnostic run, not comparable timing.

Replay on an idle SM70: three ordinary mm/addmm with explicit
FP16 output, exact-check captured outputs, then a three-way
prepacked combined matrix (column- and row-major), measure both
strided output slices and explicitly contiguous slices. Exclude
one-time packed weight construction from timings: adoption would
require packing on CPU after LoRA merge, preserving checkpoint
ownership and resident/staging layout, and testing the actual
attention path. Isolated exactness and speed are necessary, not
sufficient. Report per-projection parity/errors and median times;
replay peaks include retained reference tensors and prepacked
weights and are not production peaks. No production fusion yet.

```bash
python scripts/lingbot_video/benchmark_v100_residency.py --resident 18 --packed --native-combine --trim-vae-cache --double-host --capture-qkv \
 --previous reference-results/performance-phase16a-r18-profile-20261230-235550/summary.json
```

### Phase 16B measured result (2026-12-31 UTC)

Real [20896,2048] tokens; all 128,385,024 Q/K/V outputs exactly
match across separate and fused replays; video retains Phase 12
decoded RGB24 hash. Capture generation timing is diagnostic only.
Median projection milliseconds and allocated replay peak:

| Mode | ms | MiB |
| --- | ---: | ---: |
| Separate | 7.0743 | 606.125 |
| Column-major views | 6.9545 | 629 |
| Row-major views | 6.9678 | 629 |
| Column-major contiguous | 8.0635 | 875 |
| Row-major contiguous | 7.9447 | 875 |

The fastest case saves about 0.12 ms per call, or about 0.023 s
across all 192 blocks. Sequential measurement order and clock
variation further limit confidence in even this small advantage.
Do not integrate fused QKV. Phase 16A remains the production
performance control.

## Phase 17 — isolated Qwen3VL text encoder

Text encoding is still around 10–11 seconds per request, even once
DiT transfer overlap is optimized. For the actual Phase 12 T2V prompt
and FP16 CPU-offloaded Qwen3VL, test whether moving the unused vision
tower and LM head, calculating unused vocabulary logits, and copying
immutable weights back to CPU account for significant latency.
The standalone benchmark invokes the unmodified production encoder
for the initial exact prompt-embedding/mask anchor, then compares
instrumented full inference, language-only movement and base-model
forward, and a one-way variant temporarily binding GPU language
parameters/buffers via functional_call. The original parameters stay
on CPU in the one-way case. Both candidates use the same processor,
base-model positional indexing, hidden-state selection, cropping and
mask handling. The final original encoder call checks for state
changes. Test two trials in opposite order; log upload, inputs,
forward, extraction, return/release, cache cleanup and GC separately,
alongside peak allocation. Candidate failures are reported, not
treated as valid gains. This is a text-only probe with no DiT loaded
and no I2V/CFG claim; timings are not equivalent to full inference.
No production change until exactness and meaningful speed are shown.

```bash
python scripts/lingbot_video/benchmark_v100_text_encoder.py
```

### Phase 17 measured result (2026-12-31 UTC)

Actual Torch 2.10.0+cu126, Transformers 5.27.1, Qwen3VL text
encoder. The original production cold call was 9.9765 s; the
instrumented steady-state two-trial medians are:

| Mode | seconds | Peak allocated MiB | Exact embeddings/mask |
| --- | ---: | ---: | --- |
| Full | 7.6689 | 8934.6 | yes |
| Text-only | 7.2903 | 8141.9 | yes |
| One-way text | 1.6011 | 8141.9 | yes |

All 1,576,960 FP16 embedding values and the mask matched, including
the final original call after candidate trials. The full encoder
contains 8,875,632,256 parameter/buffer bytes including a tied head;
the language branch contains 8,044,936,704 bytes. On the original
path median upload/return are 2.0739/5.1465 s, vs 1.1766/0.0004 s
one-way. The measured 6.0679 s saving is largely avoiding CPU
allocation and D2H copies of immutable model tensors, not speeding
up the 0.19 s forward. Isolated results only; production generation
VRAM and timing remain to be verified.

## Phase 17A — full generation pilot of one-way text encoding

Opt-in `lingbot_qwen_one_way_text` on SM70 FP16 CPU-offloaded
Qwen3VL. For text-only calls, upload the language parameters/buffers
and temporarily bind via functional_call on the base model; leave
the vision branch and original host tensors untouched. Return the
same hidden-state selection, exact cropping/mask, and cleanup as
before. Keep image-conditioned calls on the original path. Validate
the CPU model state following each text-only call. No defaults change.
The benchmark requires accepted Phase 16A (not the diagnostic
Phase 16B) control, same device, CPU affinity, boot ID, native
combine hash and frozen workload before adding the new flag. It
requires exactly one activation log marker and decoded video hash
parity, with the same 18-resident double-host/native-combine/VAE-trim
configuration. No new GPU headroom limit.

```bash
python scripts/lingbot_video/benchmark_v100_residency.py --resident 18 --packed --native-combine --trim-vae-cache --double-host --text-one-way \
 --previous reference-results/performance-phase16a-r18-profile-20261230-235550/summary.json
```

### Phase 17A measured result (2026-12-31 UTC)

Accepted exact decoded RGB24 anchor on commit
`89fea0a73d4985795965720050e60c3b16baabbd`; same GPU, boot, native
combine library and affinity as Phase 16A.

| Stage | 16A seconds | 17A seconds |
| --- | ---: | ---: |
| Load models | 21.768 | 19.437 |
| Text encoder | 11.094 | 2.312 |
| DiT | 31.914 | 30.938 |
| VAE decoder | 7.251 | 7.208 |
| Pipeline | 51.331 | 41.614 |
| Total | 77.877 | 65.151 |

Driver peak 29,836 MiB vs 29,816 control; exact decoded RGB24 hash.
One-way text saves 8.782 s in measured encoder time; total improvement
12.726 s includes unrelated stage variability. Retain this option in
the next pilot.

## Phase 18 — decoder-only VAE one-way transfer

The VAE too currently migrates all model tensors to GPU and copies
them back after decoding. In the opt-in SM70 mixed VAE T2V path,
temporarily bind GPU copies of the decoder and post_quant_conv
parameters/buffers using functional_call through a forward that
delegates to the existing decode. Do not upload vision encoder
or quant_conv weights; those are unused for decoding. Preserve
original CPU tensors, decoder chunk loop, Conv3d precision and
channels-last layout, cache clearing, decoded pixels and frame
handling. Keep I2V and other tasks on the current path. Measure
uploaded bytes, upload/decode/release time; require one marker and
exact decoded hash before accepting. This is a cold full generation
comparison to Phase 17A; actual VAE time saving unknown. No default
changes or additional VRAM stop limits.

```bash
python scripts/lingbot_video/benchmark_v100_residency.py --resident 18 --packed --native-combine --trim-vae-cache --double-host --text-one-way --vae-one-way \
 --previous reference-results/performance-phase17a-r18-profile-20261231-002751/summary.json
```

### Phase 18 measured result (2026-12-31 UTC)

Accepted decoded RGB24 anchor on c772ddd659fac3009b0b8da5ea048535d7f365cb.
VAE 6.9395 vs 7.2080 s, decoder allocated peak 8275 vs 8480 MiB;
reserved peak 9732 vs 9936 MiB. Decoder upload 143.793 MiB in
0.1070 s, decode 6.1962 s, release 0.000293 s. Entire run 69.5636
vs 65.1509 s, primarily variation in model load (22.7235 vs
19.4367 s), with overall driver peak unchanged at 29836 MiB.
Retain Phase 18 opt-in provisionally; no claim of total speed gain.

## Phase 19 — real checkpoint shard loading probe

Original base loader opens each safetensors shard and converts
individual tensors to FP16 or FP32 for sensitive keys, sequentially.
Benchmark the four largest actual source transformer shards on the
same host with exact production loader and dtype selection. Compare
inherited default serial loading before/after, serial eight threads,
two workers with 8/16 intra-op threads, and four workers with 4/8
threads. Each configuration is in a fresh process to avoid thread
pool reconfiguration; report actual worker thread counts. Hash all
converted tensor bytes, shapes and dtypes outside timing, require
same digest, log source dtype distribution and peak RSS. The source
is never changed. A bounded sample avoids needing two full checkpoint
copies and the host-memory preflight accounts for input pages and
conversion allocations. No GPU free-memory sweep threshold. This
is a warm/page-cache-sensitive CPU loader diagnostic, not full
model loading or LoRA merging; report both bracketing serial control
times and speedup versus the last baseline to limit cold-cache bias.
Only adopt a winning configuration in full video tests after review.

```bash
python scripts/lingbot_video/benchmark_v100_checkpoint.py
```

### Phase 19 measured result (2026-12-31 UTC)

Accepted all seven real four-shard replays, 309 tensors, 19,998,771,712
converted bytes; identical SHA-256 17627f6eedabfcad5eb47376f42b477f08fc50110394321bc093b526fb21c6a9.
Source 171 BF16 and 138 F32 tensors. Times:

| Mode | seconds |
| --- | ---: |
| Default serial first (32 threads) | 3.328 |
| Serial 8 | 3.567 |
| 2x8 | 1.802 |
| 4x4 | 1.803 |
| 2x16 | 1.411 |
| 4x8 | 1.221 |
| Default serial last (32 threads) | 1.445 |

Peak RSS about 38,600 MiB across modes. Four workers/eight threads
1.184x faster than the final control (1.954x bracketing average);
cold/warm caching variability prevents claiming a 2x full load gain.

## Phase 19A — full checkpoint loading pilot

Opt-in `lingbot_parallel_checkpoint` overrides only the private CPU
reference LingBot unquantized loader. Four threads load safetensors
shards using the existing conversion; merge dictionaries in original
file order, reject duplicates, and verify eight intra-op threads in
each worker. Log all-shard elapsed time and peak RSS. Benchmark sets
OMP_NUM_THREADS=8 and MKL_NUM_THREADS=8 for the entire child process,
as in Phase 19; this can also influence LoRA merge and subsequent CPU
work, so total timing is a combined threading/loader pilot. Default
loader and weights are unchanged. Require accepted Phase 18 control
and exact decoded video hash, all thirteen shards, same GPU/boot/
affinity/library/frozen workload. No additional checkpoint files or
GPU headroom rule.

```bash
python scripts/lingbot_video/benchmark_v100_residency.py --resident 18 --packed --native-combine --trim-vae-cache --double-host --text-one-way --vae-one-way --parallel-checkpoint \
 --previous reference-results/performance-phase18-r18-profile-20261231-012906/summary.json
```

### Phase 19A measured result — rejected

All 13 shards loaded in 6.653575 s, peak RSS 114650 MiB (includes
mapped file pages; not a separate physical-memory measurement).
Load models 17.013 s vs Phase 18 22.724 s. DiT 31.518 s, VAE
6.920 s, total 63.711 s vs 69.564 s. Driver peak identical at
29836 MiB. However decoded RGB24 hash was
5ebbf96f754635ddb4be4df1df2f541749a46f9d7c765751b693c3e88c53bfbf
rather than anchor. Actual decoded MP4 comparison: 56,558,651 of
58,705,920 RGB byte values differ; mean absolute 17.8275/255,
RMSE 28.2347/255. Do not adopt. Thread environment globally changed
to eight threads, plausibly changing FP32 LoRA merge rounding or
other CPU work; not yet proven.

## Phase 19B — scope CPU threading to checkpoint loading

Do not override OMP/MKL environment (require unset for this pilot).
Keep four worker/8 intra-op loading, set original main intra-op
thread count aside, initialize each worker with eight threads under
a lock and wait for all to initialize before converting. Restore
original main intra-op threads in finally, after pool teardown and
before LoRA merge or other inference. Require marker logging
original/restored 32 threads on this host. PyTorch runtime thread
setting restoration is not a guarantee of identical numerical
results; require exact RGB24 anchor against accepted Phase 18,
not rejected 19A. No new VRAM or host memory threshold. Parallel
loading remains opt-in. If parity still fails, isolate full
checkpoint loading/LoRA and CPU thread configuration independently.

### Phase 19B measured result — accepted

Archive `performance-phase19b-r18-profile-20261231-022545.zip`,
commit 0d3fe9e50a45833bb31b4332503463624a8763a1.
Exact decoded RGB24 anchor; all 13 shards in 8.924 s, original
and restored threads both 32. Load 18.233 s vs 22.724 s Phase 18.
Text 2.348 s, DiT 32.138 s, VAE 6.891 s, total 65.581 s vs
69.564 s. Peak GPU used 29836 MiB unchanged; peak host RSS
114151 MiB includes mapped file pages.

## Phase 20 — detailed compute-stream breakdown

Diagnostic only, same exact Phase 19B math, checkpoint policy,
resident count, and anchor video. Record adjacent CUDA event
intervals inside the real transformer block on its current stream,
reuse existing synchronization at block boundaries, and aggregate
per-step intervals and invocation counts. Distinguish QKV projection,
Q/K normalization and RoPE, attention backend, output projection,
pre-attention modulation, post-attention residual and FFN
modulation, routing, routed experts (including dispatch/combine),
shared experts, dense FFN, and final residual. These intervals
include host submission gaps where the stream is idle; they are not
kernel-only durations. No new memory threshold or weight changes.
Require matching accepted Phase 19B control and exactly four
complete 48-block profiles. Diagnostic timing is not comparable
to prior speed runs, even if the hash matches.

```bash
python scripts/lingbot_video/benchmark_v100_residency.py --resident 18 --packed --native-combine --trim-vae-cache --double-host --text-one-way --vae-one-way --parallel-checkpoint --profile-breakdown \
 --previous reference-results/performance-phase19b-r18-profile-20261231-022545/summary.json
```

### Phase 20 measured result — accepted diagnostic

Archive `performance-phase20-r18-profile-20261231-023337.zip`.
Anchor matched, peak driver use 29836 MiB. Four passes (192 blocks):
attention backend 11.038 s, routed experts 7.565 s, pre-attention
modulation 1.947 s, between attention and FFN 1.420 s, Q/K norm/RoPE
1.326 s, QKV 1.307 s, router 0.698 s, final residual 0.661 s,
shared experts 0.595 s, attention out 0.429 s. Total DiT 31.180 s,
total 67.198 s; not a speed control because of extra event markers.

## Phase 21 — broadcast verified timestep modulation

The pre-infer path expands one t_emb over every token before the
existing time-modulation GEMM. Each block then adds its own scale
shift table to the full [20896,12288] tensor, and applies elementwise
tanh/add operations to the corresponding chunks. Keep the pre-infer
GEMM unchanged: once per transformer pass compare every actual row
against the first (torch.equal, with its synchronization cost included
in timing), fail explicitly if they differ. Feed a [1,12288] view to
all 48 blocks; the existing elementwise arithmetic broadcasts the
per-block gates, scales and shifts. No changes to RMS reductions,
precision, GEMMs, attention, route calculation or weights. The original
full temb6 remains live in this pilot, so do not claim its allocation
is eliminated; per-block modulation temporaries should be substantially
smaller. Different broadcast kernel geometry could change rounding;
require the exact decoded anchor before accepting. Compare against
Phase 19B, not Phase 20 diagnostic. No added GPU free-memory threshold.

### Phase 21 measured result — accepted

Archive `performance-phase21-r18-profile-20261231-024725.zip`.
Exact RGB24 anchor. DiT 30.842 s vs 32.138 s Phase 19B, pipeline
41.234 s vs 42.659 s. Loading varied (21.177 vs 18.233 s),
total 67.051 vs 65.581 s. Peak driver use 28276 vs 29836 MiB
(-1560 MiB). Actual FP32 row equality passed all four steps,
verification total 0.343 s.

## Phase 22 — compact timestep projection shape probe

Keep Phase 21 reference projection and full-row equality check.
On each real timestep compare first-row outputs from the actual
time-modulation operator with 1/8/16/32/64/128/256/512/1024 input
rows (including SiLU at that smaller input shape) to the original
20896-row output. Record exact matches for every timestep and
their intersection. Do not substitute probe outputs. After the
existing full-row verification clone the reference first row,
replace pre-infer output's temb6 with that clone, and use it in
all blocks. This releases the expanded tensor's live allocation
before block execution; the allocator can retain reserved memory.
Keep post-infer temb_input unchanged. Require real four-step
coverage, 49152-byte FP32 compact storage, accepted Phase 21
control and exact video anchor. Diagnostic timing is not comparable
to speed controls. No new VRAM limit. Subsequent speed pilot can
use a matching compact GEMM shape on every timestep, with full
video parity checked again.

### Phase 22 measured result — accepted diagnostic

Archive `performance-phase22-r18-profile-20261231-025241.zip`.
Exact decoded anchor. All four timesteps: only 128 and 1024 rows
matched the full projection's first row exactly; 1, 8, 16, 32, 64,
256, 512 did not. All four compact storage checks 49152 bytes.
Peak driver use 26976 MiB vs Phase 21 28276 (-1300 MiB); peak
allocated 26194.944 MiB vs 27173.888. DiT 31.999 s and total
64.683 s are diagnostic, not matched speed results.

## Phase 23 — 128-row compact timestep projection

Use exactly the smallest matching Phase 22 projection shape in the
actual pre-infer path: keep existing temb_input for post-infer,
evaluate SiLU and time_modulation on only its first 128 rows, then
clone row zero. Skip full projection, full-row equality and shape
probes. Transformer consumes the one-row FP32 result and uses the
existing broadcast arithmetic. Keep 18 residents and every other
validated Phase 21 flag. Require Phase 21 as performance control
and Phase 22 diagnostic with matching GPU, boot, workload, affinity,
binary, full decoded parity and all-step 128-row parity.
Verify four compact markers and the full RGB24 anchor again.
No additional VRAM threshold; no default configuration changes.

### Phase 23 measured result — accepted

Archive `performance-phase23-r18-profile-20261231-031919.zip`.
All four compact markers and exact RGB24 anchor. Peak allocated
26194.944 MiB and driver 26976 MiB match Phase 22. DiT 32.396 s
vs Phase 21 30.842 s; first pass slower (12.718 vs 10.949 s),
steady steps 6.543/6.498/6.477 s vs 6.571/6.595/6.577 s.
Load 17.962 s, total 65.406 s. Steady transfer ready waits
0.115/0.052/0.056 s; most PCIe transfer already hidden.

## Phase 24 — 20 residents with compact timestep projection

Use exactly the Phase 23 workload, with 20 uniform resident blocks
instead of 18. Require accepted Phase 23 control and matching GPU,
boot, affinity, workload, native library and compact markers.
Existing measured capacity gate: 26976 + 2*1200 = 29376 MiB
projected driver use versus 32768 MiB total, not a guarantee.
Expected transfers 48/28/28/28 instead of 48/30/30/30; about
6.996 GiB less H2D and host packing across the request.

Phase 23 preflight observed 30.867 GiB free, 20.990 GiB resident,
2.332 GiB two slots and peak 26.344 GiB driver used; incremental
workspace above those known quantities is about 1.889 GiB.
The original 6 GiB workspace preflight would reject 20 residents
despite measured capacity. For compact modulation only use 4 GiB
workspace estimate (more than twice the measured increment);
20*1.166 + 2.332 + 4 = 29.652 GiB, within observed preflight
free. Other configurations retain the old estimate. No runtime
free-memory cutoff; actual PyTorch OOM and existing supervision
remain authoritative. The extra residents may have limited speed
benefit since most transfer was hidden. Require decoded parity.

### Phase 24 measured result — correct, no speed benefit

Archive `performance-phase24-r20-profile-20261231-035402.zip`.
Exact anchor and 29376 MiB peak driver usage (+2400 MiB).
Transfers 48/28/28/28. First step 19.793 s vs Phase 23
12.718 s; later 6.462/6.500/6.477 s vs 6.543/6.498/6.477.
First host packing 12.609 s vs 5.626 s and FFN stream interval
7.953 s vs roughly 2.14 s steady. Host stalls are plausible,
but the event timing includes launch gaps and does not establish
kernel slowdown or paging. Retain 18 residents for next pilot.

## Phase 25 — direct raw host packing

The existing reference packed layout validates dense nonoverlapping
physical spans, including transposed matrices. For the opt-in
double-host path copy physical bytes directly into the aligned
pinned buffer offsets with ctypes.memmove, rather than dispatching
individual PyTorch CPU copy operations. Check CPU/dtype/span and
reject lazy conjugate/negative views. Preserve immutable source
dictionaries, initialized padding, both stream/slot ownership
contracts, and all GPU math. No new allocators or memory limits.
Collect thread-local minor/major faults during packing per pass
(not whole-process paging evidence). Test 18 residents against
accepted Phase 23. Extend the real SM70 staging smoke test to
exercise direct copies including dense transpose and nonzero
storage offsets, repeated passes and exception recovery. Require
all 138 transfers and the decoded anchor. Performance uncertain:
single-thread memcpy may lose to parallel PyTorch copies.

### Phase 25 measured result — correct, slower

Archive `performance-phase25-r18-profile-20261231-042015.zip`.
Exact anchor, 26976 MiB peak driver unchanged. Raw host packing
10.910/5.001/5.288/4.536 s vs ordinary Phase 23
5.626/1.977/1.831/1.803 s. DiT 35.314 s vs 32.396 s.
Total 67.143 s vs 65.406 s. Packing-thread minor faults
633838/519195/795205/106501, major 38/0/0/0.
No evidence that raw copies are faster. Retain ordinary packing.
Faults alone do not prove swap or NUMA migration.

## Phase 26 — matched NUMA memory policy A/B

Existing hardware reports two nodes ~64/60 GiB and V100 on node 0.
Peak CPU checkpoint-loader RSS ~114 GiB includes mapped file pages,
so do not bind all memory to the GPU-local node. Test default
memory policy (26A) vs numactl --interleave=0,1 in inference child
(26B), identical Phase 23 flags, 18 residents, same affinity and
intra-op threading. No global sysctl, cache dropping, or library
changes. Log effective policy/mask from numactl --show in the
child before exec and verify it. Record system-wide /proc/vmstat
deltas and available/swap memory before/after; these are not
process-specific evidence. Require exact decoded anchor for both.
Run A then B sequentially; repeat in reverse order if variability
could explain the difference. Compare all stages, particularly
first pass, steady passes and checkpoint loading. Interleaved
memory can increase remote NUMA access to staging buffers.

### Phase 26 measured result — no meaningful benefit

Both 26A (default) and 26B (interleave) confirmed requested policies,
all 138 transfers and exact decoded parity. DiT 32.019 vs 31.819 s,
total 67.572 vs 68.577 s; Phase 23 65.406 s total. Peak driver
26976 MiB in both. Interleave reduced system-wide NUMA hint faults
3154842 to 194 and migrations 306068 to 11, but swap reads/writes
remained 1366845/1391482 vs 1349925/1356053 pages. These are host-wide
counters, not process attribution. Keep default memory policy.

## Phase 27 — independently owned checkpoint tensors

The base CPU loader uses safetensors mmap views and .to(dtype).
When source and destination dtype match (e.g. sensitive FP32
weights), .to may return the original mapped tensor. A retained
view can keep its source shard mapping alive alongside anonymous
converted FP16 tensors. Phase 26 peak RSS was 109.8/112.4 GiB
despite only about 57 GiB of model weights; mapped pages are not
all anonymous RAM, so RSS alone cannot establish swap pressure.

Opt-in owned checkpoint mode uses the same safetensors key
filters and dtype conversion with copy=True for every tensor;
converted tensors still need only one destination allocation,
while same-dtype tensors now own independent memory. No disk
cache, model modifications, quantization, NUMA changes or changes
to scoped 4x8 CPU workers and 32-thread restoration. May lower
file-backed RSS and improve available host memory, but additional
same-dtype copies could offset benefits. Capture post-conversion
process RSS/anonymous/file/swap and one-second /proc process and
host counters during the request. Compare Phase 23 and 26A
timings, all 138 transfers and decoded anchor. No new memory cap.

### Phase 27 measured result — accepted, new fastest

Archive `performance-phase27-r18-profile-20261231-045810.zip`.
Exact anchor; all 138 transfers and 26976 MiB peak VRAM unchanged.
Checkpoint peak RSS 65372.270 MiB vs 112446.609 MiB Phase 26A.
At loader exit RSS 59800236 KiB, anonymous 59336260 KiB,
file-backed 453736 KiB, process swap zero. Sampled process swap
zero throughout, host-wide swap reads/writes just 94/4 pages
vs 1366845/1391482 in Phase 26A. No proof every prior swap
event was caused by the benchmark, but the reduction is striking.
Phase 27 load 15.767 s, DiT 30.242 s, total 60.923 s.
First step 10.480 s vs Phase 23 12.718 s, steady
6.628/6.559/6.522 s, first packing 3.604 s vs 5.626 s.
Keep owned checkpoint and default NUMA policy.

## Phase 28 — retest 20 resident blocks with owned checkpoints

Phase 24's 20-resident run passed decoded parity at peak driver
29376 MiB but first pass was disproportionately slow (19.793 s),
consistent with host stalls, not proven to be caused by swap.
Phase 27 frees retained shard mappings and almost eliminates
observed swap traffic, so retry the already validated residency
configuration with the improved loader. Use accepted Phase 27
18-resident control; check matching workload fingerprint ignoring
resident count, GPU, boot, binary, CPU affinity, compact projection
markers, independently owned shard marker and decoded anchor.
Existing capacity projection 26976 + 2400 = 29376 MiB, less than
32768; no new VRAM threshold or model changes. Expected transfers
48/28/28/28 vs 48/30/30/30, saving ~6.996 GiB H2D per video.
Measure same host telemetry, first and steady step timing, and
exact RGB24 parity; extra residents may still provide little
benefit since nearly all steady H2D latency is already hidden.

### Phase 28 measured result — small DiT gain, retain 18 residents

Archive `performance-phase28-r20-profile-20261231-051214.zip`.
Exact anchor, 29376 MiB driver peak, 48/28/28/28 transfers.
No process swap; 73/305 host-wide swap read/write pages.
First step 10.281 s vs Phase 27 10.480 s; steady
6.482/6.473/6.525 vs 6.628/6.559/6.522 s. DiT 29.902 s
vs 30.242 s; total 63.250 s vs 60.923 s. The extra 2.34 GiB
VRAM is not worthwhile for a 1.1% DiT reduction. Model loading
difference can be run-to-run variability. Keep Phase 27.

## Phase 29 — compact final-output modulation shape probe

Post-infer still projects the duplicated FP32 timestep input
across all 20896 tokens into a 4096-wide final modulation.
Probe whether full projected rows are equal and whether the first
row of smaller 1/8/16/32/64/128/256/512/1024-row projections is
exactly equal to the original first row at each actual timestep.
Record CUDA event intervals for full and compact SiLU/projection;
these diagnostic timings include launch gaps and are not formal
speed measurements. Keep the original full projection and all
subsequent arithmetic unchanged. Require accepted Phase 27
control at 18 residents and the decoded anchor. Mark entire
diagnostic runtime non-comparable. A subsequent pilot can use
the smallest matching shape and stop retaining the ~163 MiB
expanded FP32 timestep input across DiT, and avoid allocating
the ~326 MiB full final modulation. Do not assume that the
128-row shape selected for the different pre-infer projection
will also match the post-infer weights. No new memory limits.

### Phase 29 measured result — no exact compact candidate

Archive `performance-phase29-r18-profile-20261231-052412.zip`.
All four full projection rows uniform but no shape from 1 through
1024 matched row zero at any step. Full SiLU/projection averaged
29.08 ms, so removing it saves at most ~0.116 s per video, excluding
other allocation effects. Diagnostic retained original decoded
anchor; do not compare its total runtime. Keep Phase 27 post-infer.

## Phase 30 — SM70 elementwise modulation fusion

Phase 20 profiled the pre-attention modulation, between attention
and FFN, and post-FFN residual at 1.947 + 1.420 + 0.661 s for
192 blocks, including normalization; only a subset is epilogue
work. Keep the existing RMS normalization/reduction and all
GEMMs. Fuse FP16 normalized input times FP32 broadcast scale plus
FP32 shift into one kernel and convert once at the output.
For gated residual, multiply FP32 gate by FP16 normalized
input, round to FP16 before adding the original FP16 hidden
state, and round sum to FP16. Explicit mul/add rounding, no FMA
or fast math, half2 loads/stores, current PyTorch CUDA stream.
Validate all operands (including alignment) and the real decoded
anchor. Separate library preserves native combine binary identity.
Require 768 calls across four steps. Smoke test finite random
inputs and signed zeros/small values at 1, 17, 20896 tokens,
compare FP16 bit patterns against eager Torch. Then run the
Phase 27 18-block control configuration with native modulation
only. No memory limits or default operator changes.

### Phase 30 measured result — accepted, new fastest

Archive `performance-phase30-r18-profile-20261231-053654`.
All 768 fused calls, 138 transfers, exact decoded anchor.
First DiT step 10.207 s, subsequent 6.337/6.350/6.390 s;
DiT 29.350 s vs Phase 27 30.242 s, total 59.563 vs 60.923 s.
Peak driver 26976 MiB, unchanged. Keep Phase 30.

## Phase 31 — fuse RMS normalization epilogue into SM70 modulation

RMSWeightFP32.apply first computes FP32 variance and rsqrt,
multiplies FP16 input by the FP32 inverse RMS and FP32 norm
weight, then rounds to input FP16 dtype. Keep variance and
rsqrt expression in PyTorch; fuse the two separately rounded
FP32 multiplications, explicit FP16 norm rounding, and Phase 30
affine or gated residual sequence. Only contiguous FP16 inputs
and FP32 norm weights, FP32 broadcast scale/gate/shift are
accepted. The actual weight lookup is preserved. No reduction,
attention, GEMM, or precision changes. Separate native library
preserves Phase 30 binary identity; require the accepted
Phase 30 control with matching prior library hash/768 calls.
Smoke test bit patterns for 1/17/20896 tokens and verify all
768 fused calls and decoded anchor on the full workload.
No new VRAM limits. GPU build and parity pending.

### Phase 31 measured result — accepted, fastest denoising

Archive `performance-phase31-r18-profile-20261231-221153.zip`.
Exact decoded anchor, 768 fused RMS modulation calls. DiT
28.584 s vs 29.350 s Phase 30, steady 6.134/6.140/6.149 s
vs 6.337/6.350/6.390 s. Peak driver 26816 MiB vs 26976 MiB.
Overall time 60.383 s vs 59.563 s; model load and text encode
variation offset the denoising improvement. Retain Phase 31
for the next isolated computation pilot.

## Phase 32 — fuse FP16-to-FP32 square before RMS reduction

Phase 31 still allocates a full FP32 input cast then a full
FP32 square before the mean, for each of 768 RMS epilogues.
Convert half2 to float2 and square each element using
explicit rounded FP32 multiplication in a single kernel.
The resulting contiguous FP32 matrix is passed to the same
Torch mean and rsqrt, not a custom reduction. Keep both
previous shared libraries intact and record the new hash.
The synthetic smoke test exhausts finite FP16 bit patterns
and checks FP32 square and variance parity, plus epilogue
parity at 1/17/20896 tokens. Require all 768 square calls,
768 RMS epilogue calls, full decoded anchor and identical
Phase 31 control identity. No additional VRAM limits.

## Phase 44 — matched long-video reconsideration sweep

Supersedes the proposed single short-video diagnostic; the old
diagnostic flag is retained for separately labelled troubleshooting,
not for these timing comparisons. Use the accepted Phase 43
result's config and request as provenance (original decoded hash,
commit, GPU UUID, native library hashes and 18 residents).
Generate three new independent 832x480, 97-frame, 24 fps,
four-step 0.5-strength LoRA control videos, then compare variants
one flag at a time against the appropriate new control. The
97 frames are 96 intervals, double the previous 48; 98 is not
valid for the model's 4n+1 frame constraint. Keep the original
seed for each of three distinct prompts (market, fox, sailboat),
including four-second timing in the structured captions. Rotate
candidate order after each prompt's control. Each configuration
runs once per prompt, 24 inference attempts in total.

| Configuration | Previously inconclusive phase | Change from Phase 43 |
| --- | --- | --- |
| Phase 43 | 43 | none |
| Bulk split SwiGLU | 4 | full-route activation using the accepted native LUT, one launch per block |
| Kernel-only attention graph | 9 | persistent BHSD buffers and kernel capture/replay; copies and capture overhead included |
| Fused QKV | 16B | prepack merged CPU weights as one column-major GEMM; native Q/K need contiguous copies, V remains a view |
| NUMA interleave | 26B | child memory policy interleave 0,1 |
| Twenty residents | 24/28 | 20 instead of 18 residents |
| Skip attention metadata | 33 | omit unused per-block CUDA sequence metadata |
| Full Q/K RMS/RoPE | 37 | full Q/K launch with the accepted independent full RMS modulation |

Phase 16B's fully contiguous three-output replay was clearly
slower; do not test it as a separate candidate. The view pilot
necessarily pays for Q/K copies on the current native path;
the end-to-end timings include this cost and CPU prepacking.
Do not retest grouped GEMM, global checkpoint-thread changes,
compact final output modulation, raw host pack, FP32
channels-last VAE, or slower attention backends: known numerical
or performance disadvantages. Other accepted improvements
remain enabled. No automatic default changes.

Compare exact decoded RGB24 hash to the same prompt's new
Phase 43 control; keep mismatching videos and individual timing
records but disqualify the candidate from adoption. Require
complete 192-block coverage, four denoising steps and correct
97-frame metadata. Record total, DiT, VAE, attention and FFN
timing, peak GPU use, VM counters, and per-prompt speed ratios.
Report median paired speedup and all three exact-match outcomes;
a candidate with any failed/missing run cannot qualify. Keep
the existing GPU supervision and capacity preflight; no new
minimum free-memory cutoff. Candidate-specific failures do not
prevent attempting the other workloads if the device is idle;
a failed control or GPU safety/interference condition stops
and archives partial results. If 18 residents cannot complete
the longer control, a separately labelled 16-resident sweep is
available, not equivalent to the current 18-resident version.

Run with the same Python environment and locally built libraries:

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_long_sweep.py \
  --control reference-results/performance-phase43-r18-profile-20261231-233656
```

No GPU execution in the development workspace. Verify actual
long-sequence memory, graph support and parity on physical V100.

### Phase 44 measured result — retain Phase 43

Archive `performance-phase44-long-r18-20261231-235515.zip`.
All 24 generations completed at 97 frames; all 21 candidate
videos match their respective control's decoded RGB24 hash.
Median paired total speedups (versus Phase 43): bulk SwiGLU
0.9998x, attention graph 1.0010x, fused QKV 0.9942x, NUMA
interleave 0.9767x, 20 residents 0.9842x, metadata bypass
0.9850x, full Q/K 0.9899x. No candidate warrants adoption.
18 residents use up to 29094 MiB versus 31494 MiB at 20.
Bulk SwiGLU reaches 31052 MiB. Three Phase 43 controls have
median total 100.066 s, DiT 62.269 s, attention 44.025 s,
FFN 13.451 s. Actual token counts: 39615, 39182, 39190.
Do not retest these seven candidates merely because they
are exact. Focus on the dominant dense-attention cost.

## Phase 45 — detailed 97-frame production-path profiling

Reuse all three actual Phase 44 Phase 43 controls (market,
fox, sailboat), same 832x480 resolution, 97 frames, seed,
four denoising steps, 18 residents, previous native libraries,
and eager vendored 1CatRT. Verify the Phase 44 commit, config
and request fingerprints, actual token counts and all three
decoded hashes. No rejected features enabled. Only add three
diagnostic profiling flags. Run each prompt once; verify new
outputs against its corresponding 97-frame control.

Extend existing adjacent compute-stream CUDA event intervals,
without per-operation synchronization. Separate Q, K, V
projection GEMMs, Q/K normalization plus RoPE, metadata,
BSHD-to-BHSD conversions/output allocation, the actual 1CatRT
library launch interval, backend return, and attention output
projection. Also retain the full block/FFN breakdown (router,
dispatch, expert compute/combine, shared projections,
activation, down projection, modulation and residuals).
Save per-block times for all 48 layers and all four steps;
check 192 intervals per stage per workload and consistent
totals. Report median per-stage totals and per-call range,
kernel share, and effective dense logical TFLOP/s based on
two attention matrix products (not a hardware counter).
Intervals include any compute-stream gaps/launch latency,
not exclusively kernel execution; detailed event overhead
and changing host load mean these timings are diagnostic,
not final performance comparisons. No changes to kernel
binaries or accepted configuration. No additional VRAM floor.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_long_profile.py \
  --control reference-results/performance-phase44-long-r18-20261231-235515
```

Results are archived as `performance-phase45-long-r18-profile-*.zip`.
No physical GPU profile has been run in development.

### Phase 45 measured result — dense kernel dominates

Archive `performance-phase45-long-r18-profile-20270101-005612.zip`;
all three complete and decoded RGB24-exact. Median attention
44.017 s, of which 39.832 s (90.55%) is the 1CatRT kernel launch
interval. Effective logical throughput 60.648 TFLOP/s. Q/K/V
projection 0.838/0.835/0.833 s, output projection 0.828 s,
layout conversion 0.386 s, Q/K norm/RoPE 0.299 s, metadata
0.154 s. Expert compute 10.444 s is the next-largest measured
stage. Do not prioritize small attention epilogue optimizations
over the dominant kernel. The event times are not exclusive
hardware counters.

## Phase 46 — actual long attention operands and hardware counters

The vendored D128 noncausal register-P kernel uses 128x128
tiles, 256 threads and 96 KiB of shared memory, allowing one
resident CTA/SM on Volta. Before changing arithmetic, determine
whether issue/warp scheduling, tensor instructions, shared
memory, cache or HBM activity is limiting the kernel.

Reuse the three exact Phase 44 97-frame controls and their
18-resident Phase 43 production configuration. Capture the
first actual post-RoPE Q/K/V and attention output per prompt
on the accepted eager 1CatRT path, and require the full
generation's exact decoded RGB24 output. No synthetic or
shorter sequence substitution. New capture flag is opt-in.
Keep the large raw tensors locally outside the result ZIP;
manifest records path, bytes, SHA256, tokens and decoded
reference. Expect about 1.9 GB total raw inputs.

Separate clean, five-repeat replay (two warmups, exact
captured FP16 output required) from Nsight Compute replay.
Profile one matching actual register-P kernel invocation per
prompt after two warmup launches; collect LaunchStats,
Occupancy, SpeedOfLight, SchedulerStats, WarpStateStats and
MemoryWorkloadAnalysis. Clock/cache controls are left alone
and existing GPU supervision remains active. Archive CSV,
native .ncu-rep, telemetry and small summaries/videos. Report
isolated replay and counter overhead separately; isolated
hardware counters need not match complete production pipeline
conditions. No automatic changes to kernel binaries or accepted
config. No additional VRAM floor.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_attention_counters.py \
  --control reference-results/performance-phase44-long-r18-20261231-235515
```

If Nsight Compute is unavailable or profiling counters are
restricted, use `--capture-only` for exact captures and clean
replay. Once counter access is available use
`--reuse-captures reference-results/<previous-phase46-directory>`
with the same `--control` to avoid generating again. Do not
disable the GPU driver's profiling security policy automatically.
The default launcher discovers ncu in PATH or CUDA 12.9,
and `--ncu /path/to/ncu` overrides it. GPU/NCU execution
remains untested in development.

## Phase 47 — register and shared-memory occupancy pilots

Phase 46's three real 97-frame captures measured approximately
205–209 ms per register-P kernel. The kernel used 255 registers/thread,
96 KiB shared memory, one 256-thread CTA/SM, and 12.5% occupancy.
DRAM throughput was only approximately 15–18% of peak, so the next
pilot targets resource limits rather than reduced arithmetic precision.

Derive three standalone experimental SM70 libraries from the pinned
vendor source, without modifying the production library or configuration:

| Pilot | Query/key tile | Shared memory (D128) | Launch bounds |
| --- | --- | --- | --- |
| regp128 (accepted control) | 128/128 | 96 KiB | 256, 1 |
| bm64-separate | 64/128 | 80 KiB | 256, 1 |
| bm64-alias | 64/128 | 48 KiB | 256, 1 |
| bm64-alias-lb2 | 64/128 | 48 KiB | 256, 2 |

Preserve each query's FP32 attention arithmetic, FP16 probability
conversion, 128-key tile and online softmax ordering. The alias pilots
add barriers before overwriting shared K/V storage. Halving the query
tile increases CTA count and duplicates some K/V movement; the reduced
register demand and potential two CTAs/SM must overcome that cost.
Launch bounds alone do not guarantee increased achieved occupancy.

Reuse all three hash-validated Phase 46 captures; no video regeneration
or privileged counter access is necessary for this isolated timing.
Require exact FP16 bit patterns and finite values before and after
timing. Pre-stage BHSD inputs, use two warmups and seven interleaved,
rotated CUDA-event samples. Record paired speedups, compiler register,
stack/spill reports, patches, telemetry and comparison results in a ZIP.
Only an exact and consistently faster pilot merits further hardware
counter and three-prompt full-video RGB24 validation. No automatic
adoption, and no added VRAM floor.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_attention_occupancy.py \
  --captures reference-results/performance-phase46-long-r18-counters-20270101-015719
```

The source transformation is CPU-tested against the pinned source.
CUDA compilation and numerical/speed validation require the server.

## Phase 48 — diagnose parity failures and direct staging

Phase 47 compiled all three pilots, but all three were finite and
non-bit-exact on all three long captures; none was timed or adopted.
The separate K/V variant used 191 registers/thread, the alias variant
190, and the alias with launch bounds 2 used 128 with 252 bytes
spill stores and 264 bytes spill loads (D128 compiler reports).
Production median times were 209.76, 206.94 and 206.62 ms.

Phase 48 replays the rejected libraries **only for diagnosis**, never
performance selection. Hash-check them and the original 97-frame
captures. Recompile the unchanged vendor source as a separate control
to distinguish compiler/toolchain effects from source changes.
Report bit and numerical mismatch counts, signed-zero differences
(the difference between those counts for finite values), mean/max
absolute error, FP16 ULP histogram, row-mod-16 and head counts,
and repeatability. Do not relax production parity.

Test one new direct-staging pilot: retain 64 query rows, 128 keys,
48 KiB shared K/V and launch bounds (256,2), but eliminate the live
K/V prefetch arrays by loading vector segments directly into shared
memory after the preceding consumers finish. This may lower spilling
at the expense of prefetch overlap; measure only if bit-exact and
repeatable, and then require parity again after interleaved timing.
No modifications to the accepted production library. No added VRAM
floor; no full video regeneration or privileged profiling required.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_attention_diagnostics.py \
  --previous reference-results/performance-phase47-long-occupancy-20270101-020452 \
  --capture-source reference-results/performance-phase46-long-r18-counters-20270101-015719
```

Requires the retained Phase 47 hidden build directory and Phase 46
hidden captures directory. The source transformation has CPU checks;
CUDA compilation, FP16 diagnostics and timing require the server.

## Phase 47 redo — performance and visual differences

The original Phase 47 stopped timing non-bit-exact kernels. This redo
uses the same four hash-verified binaries and real 97-frame captures,
but times all finite candidates, independent of their exactness.
Records first and repeated output finiteness, repeatability, bit/value
mismatch counts, relative mismatch fraction, FP16 ULP distribution,
absolute error, and seven rotating/interleaved kernel-event timings.
The unchanged production control still must be exact.

Generate fresh matched 832x480, 97-frame, four-step videos for market,
fox and sailboat for all finite variants (12 videos if all qualify).
The benchmark-only child entry binds the chosen verified binary to
the existing eager adapter; production files and default selection
are unchanged. Reuse validated Phase 44 configs, seeds and prompts;
keep decoded-nonidentical videos and compare timing irrespective of
decoded parity. Report decoded RGB24 MAE, RMSE, PSNR, changed channel
and pixel fractions, max error and per-frame metrics. PSNR is null
for identical videos. The result directory includes index.html with
the playable MP4s and JSON summary. This is not automatic adoption.
Full-video timing uses the existing component/staging profiling and
does not add a per-attention-call finite check; replay tests finiteness
on the actual captured call.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_attention_review.py \
  --previous reference-results/performance-phase47-long-occupancy-20270101-020452 \
  --capture-source reference-results/performance-phase46-long-r18-counters-20270101-015719 \
  --control reference-results/performance-phase44-long-r18-20261231-235515
```

## Phase 48 direct-staging performance review

The Phase 47 redo found all three original BM64 candidates slower
than production, despite only about 0.002% of captured FP16 values
differing by one ULP. Their decoded videos matched each other but
not production. They are not retested here.

Phase 48 recompilation of the original kernel remained bit-exact.
The new direct-staging kernel compiled at 127 registers per thread,
48 KiB shared memory, zero stack frame and zero spill loads/stores,
compared with 128 registers and substantial spilling for the old
alias-LB2 kernel. Its numerical mismatch counts matched the other
BM64 variants, but the exact-equivalence gate prevented timing.
This follow-up reuses only the two verified production/direct
binaries and all three actual long captures. It measures all finite
outputs with the Phase 47 redo's interleaved CUDA-event method.
The direct kernel advances to fresh matched 97-frame videos if
repeatable and faster on all three workloads; otherwise it archives
isolated performance and errors without wasting video generation.
Use `--force-videos` if visual review is still desired. No automatic
adoption, no changes to production and no added VRAM floor.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_attention_review.py \
  --phase48-direct \
  --previous reference-results/performance-phase48-long-attention-diagnostics-20270101-021947 \
  --capture-source reference-results/performance-phase46-long-r18-counters-20270101-015719 \
  --control reference-results/performance-phase44-long-r18-20261231-235515
```

## Phase 49 — 128-query tiles with 512-thread CTAs

Phase 48 direct staging was spill-free (127 registers) but measured
294.65/292.71/293.85 ms against production 210.58/207.26/206.38 ms.
All three captures were repeatable and finite, with the same small
one-ULP discrepancies as the Phase 47 pilots. The 0.707x median
paired throughput rules out that implementation on performance.

Preserve the accepted 128-query by 128-key geometry and separate
Q/K/V shared buffers (96 KiB for D128), but distribute 128 query
rows among 16 warps of eight rows rather than eight warps of
sixteen rows. This preserves K/V reuse per CTA and doubles potential
active warps with one CTA/SM. 512 threads in Volta's 65536-register
SM limit imply at most 128 registers/thread; compiler spilling
and reduced per-warp reuse may still outweigh the occupancy gain.

Compile two independent pilots: keep the regular K/V prefetch
arrays (now four uint4 values per thread for D128, rather than
eight), or directly stage K/V with separate buffers and no extra
alias barriers. Retain the original 128-key online softmax.
Both variants are isolated; retain compiler reports and patches.
Require finite outputs for timing, report exactness separately,
and render matched full 97-frame videos only for repeatable
candidates faster on all three captures (or explicitly force).
No production changes or additional memory thresholds.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_attention_review.py \
  --phase49-wide \
  --previous reference-results/performance-phase48-direct-review-20270101-030107 \
  --capture-source reference-results/performance-phase46-long-r18-counters-20270101-015719 \
  --control reference-results/performance-phase44-long-r18-20261231-235515
```

### Phase 49 result — reject both wide pilots

All three long captures completed; 128-query/512-thread prefetch
and direct variants achieved 0.8413x and 0.6986x median paired
throughput. Both differ by at most one FP16 ULP on roughly 0.002%
of values. Neither warrants a video run or production integration.
Archive: performance-phase49-wide-review-20270101-030606.zip.

## Phase 50 — packed gate/value expert projection replay

Phase 45 measured 10.444 s of expert compute, the largest stage
after dense attention. Production evaluates the two FC1 projections
separately for each of 128 routed experts. Test one wider GEMM
instead: either token-major output with contiguous gate/value
copies, or feature-major output with contiguous splits and a
transposed activation operand for FC2. The latter avoids the split
copies. Both reuse the existing native dispatch, FP16 LUT
activation, and native weighted combine. This is not grouped GEMM
or bulk activation; neither previously rejected path is retested.

Capture the first real routed call from each of the three exact
97-frame production controls. Enable the existing diagnostic
capture with native combine, retaining the actual routed result.
Replay must match production bitwise before timing candidates.
Report candidate numerical deviations, determinism, route counts,
nine rotating timing rounds and incremental allocation peaks.
Prepacking time and permanent packed weights are excluded from
the per-call timings; the replay retains both weight layouts for
comparison. If a layout wins, a separate follow-up must integrate
packing into staging and measure complete videos, total VRAM,
and decoded video deviation. No new production backend or VRAM
floor. No candidate full videos at this replay stage.

Run:

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_moe_packed.py \
  --control reference-results/performance-phase44-long-r18-20261231-235515
```

Raw captures remain in a hidden sibling directory, outside the ZIP.

### Phase 50 result — retain separate projections

The completed archive performance-phase50-long-moe-packed-20270101-032314.zip
contains three exact 97-frame controls. Packed-row replay was 0.9826x
median paired throughput, packed-transposed 0.6584x. Both were finite
and repeatable but respectively changed 39.47–40.13% and 43.28–44.68%
of routed outputs (maximum absolute difference 0.5). Reject both:
no demonstrated benefit even excluding one-time packing.

## Phase 51 — independent expert streams

Reuse the three verified Phase 50 captures (no new model load).
Expert route counts range 106–8590; median 2297–2336, so most
individual GEMMs have substantial M. Test whether scheduling
independent experts across two or four CUDA streams fills
launch/tile tails; contention or stream overhead can also reduce
performance. Keep all three original GEMMs, original LUT,
dispatch and combine. Wait for the caller stream before workers
read operands and join workers before combine or reuse. Distinct
experts write disjoint output slices. No change to model defaults.

Compare production with two and four streams, rotating nine
rounds, recording CUDA event latency covering dispatch through
combine and worker joins, incremental allocated peak, numerical
deviation and exactness for every timed call. No new memory
threshold. Any apparent winner still needs full 97-frame A/B
videos and integrated VRAM/staging validation. No repeated
packed or grouped pilots.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_moe_streams.py \
  --previous reference-results/performance-phase50-long-moe-packed-20270101-032314
```

The original hidden Phase 50 raw capture directory must remain
present. Phase 51 archives only results/logs, not the raw operands.

### Phase 51 result — both concurrent pilots advance

Archive performance-phase51-long-moe-streams-20270101-041437.zip.
Two streams achieved 1.2085x median paired routed-MoE throughput
(62.86/62.19/62.02 ms baseline, 52.28/51.46/51.26 ms candidate).
Four streams achieved 1.1948x. Both matched every captured FP16
value in all nine timed iterations per prompt. Shared-process
replay peak allocated memory was about 3.2 MiB lower for both;
this is not an integrated VRAM/reserved-memory result.

## Phase 52 — full long-video concurrent expert integration

Add an opt-in LingBot setting lingbot_v100_moe_expert_streams
(2 or 4; default 1). Use the same round-robin worker implementation
as the replay, original separate GEMMs, native dispatch/LUT/combine,
and explicit parent-to-worker and worker-to-parent waits. The join
precedes combine and completion of each block, protecting both
resident and reusable staged weight storage. No change to defaults,
native library binaries, resident count, or free-memory limits.

Compare both successful candidates with a fresh production control
on each 97-frame prompt at 18 resident blocks, 200 W and the same
Phase 44 validated configuration. Rotate order across prompts;
verify cumulative concurrent-expert call counts on all 192 blocks.
Archive all completed videos including any nonexact candidates,
decoded RGB24 deviations, component and end-to-end timings,
telemetry and a browser comparison page. No adoption until the
integrated measurements are available.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_moe_streams_video.py \
  --control reference-results/performance-phase44-long-r18-20261231-235515 \
  --previous reference-results/performance-phase51-long-moe-streams-20270101-041437
```

### Phase 52 result — adopt two streams for the validated preset

Archive performance-phase52-long-r18-moe-streams-20270101-042001.zip,
commit 8f99bc3f6be80edf5dee7ca61ebfadebe169003c. All nine 97-frame
videos completed and were RGB24 exact. Two streams produced
1.01205x median paired DiT and 1.0791x FFN throughput, versus
1.00998x and 1.0967x for four streams. Two streams were faster
in DiT on all three prompts and peak driver VRAM was 29438 MiB,
compared with 29216 MiB for the old control and 29682 MiB for four
streams. Total throughput medians were 1.01095x and 1.01242x,
respectively, but loading variation dominates that small difference.
Adopt the two-stream configuration as the new named validated
preset configs/lingbot_video/lingbot_video_v100_phase52.json,
copied exactly from the successful archive. Keep the older config
and generic default behavior for compatibility. No new VRAM floor.

## Phase 53 — use the caller as one of two expert workers

The validated two-stream path allocates two additional CUDA streams
besides the caller. Test replacing one auxiliary worker with the
caller itself, intending to reduce allocator/BLAS workspace
fragmentation and stream handoff overhead. Keep round-robin
assignment, native ops and GEMMs; the sole auxiliary stream waits
on the caller before work, and the caller joins it before combine
and staging-slot release. Do not wait on the caller itself.

Opt-in setting lingbot_v100_moe_parent_stream=true requires
exactly two expert streams. Test the new preset as a fresh control
and the parent-worker pilot, three 97-frame videos each, with
rotated run order. Require all 192 calls and matching decoded
RGB24, report both timing and deviation even on mismatch. Preserve
18 residents, same native libraries and 200 W. Verify the original
Phase 44 reference and Phase 52 accepted configs and videos.
No change to the validated preset or existing memory supervision.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_moe_parent.py \
  --control reference-results/performance-phase44-long-r18-20261231-235515 \
  --previous reference-results/performance-phase52-long-r18-moe-streams-20270101-042001
```

### Phase 53 result — retain Phase 52 preset

Archive performance-phase53-long-r18-moe-parent-20270101-044240.zip,
commit 386ba339b334e56e0183389af87346a96baee3b0.
All six 97-frame videos were exact. The parent worker achieved
0.9953x median paired DiT, 1.0020x FFN and 1.0041x total throughput,
with peak driver VRAM 29316 vs 29438 MiB. Per-prompt savings
82–122 MiB, but slower DiT on two of three prompts. Keep the
existing two-worker Phase 52 preset; leave parent-worker opt-in
for small VRAM savings. Further scheduling variants have diminishing
return; investigate the ~13-second VAE decode.

## Phase 54 — detailed long-video VAE module profiling

Use the accepted Phase 52 preset and all three actual 97-frame
prompts at 18 residents and 200 W. Capture real final DiT latents
before VAE (existing capture hook; small tensor files included in
ZIP with SHA256). Profile the real one-way mixed-convolution
decoder using temporary CUDA-event forward hooks: post-quant,
whole model, decoder per temporal chunk, major decoder stages,
Conv3d/Conv2d and other leaf modules. Collect actual input/output
shape and weight/input dtype per module and shape. No synthetic
operands or change to math. Require 25 latent/decoder chunks,
97 decoded frames, all 192 expert-stream calls and exact decoded
video hashes. Synchronize only at the existing decode boundary
and remove all hooks. Profile intervals are inclusive and nested,
so do not sum overlapping categories; outer minus decoder and
post-quant includes output assembly, unpatchify, cache and host
gaps rather than exclusive kernel counters. Profiling overhead
and tensor capture mean timings are diagnostic, not speed claims.

Use raw captures in a future isolated VAE replay to compare a
specific optimization against the unchanged mixed decoder.
No production default changes or additional VRAM stops.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_long_vae_profile.py \
  --control reference-results/performance-phase44-long-r18-20261231-235515 \
  --previous reference-results/performance-phase52-long-r18-moe-streams-20270101-042001
```

### Phase 55: actual-latent VAE padding/layout replay

Phase 54 measured roughly 13.03 s VAE wall time at 97 frames;
the decoder itself took 11.89 s, with 7.11 s in decoder Conv3d
inclusive intervals. The final two upsampling blocks took 8.85 s
combined. Output assembly outside the decoder/post-quant intervals
was only ~16 ms and is not the priority.

Test two decoder-only candidates, independently of the DiT:
explicit channels-last-3d layout after the existing causal padding,
and the same channels-last layout with spatial padding delegated to
Conv3d (temporal history and left padding remain explicit).
Keep the existing FP16 convolution weights/input casts, FP32 outputs,
FP32 non-convolution layers, CPU one-way upload, and actual captured
latents for all three 97-frame prompts. Each variant runs in a fresh
process per prompt, recording one cold and two repeated decodes;
video encoding and comparisons are outside the timed interval.
Compare against the fresh control and original Phase 54 RGB24 hashes;
report raw frame exactness, MAE/max error in 8-bit units, PSNR, changed
fraction, repeatability, peak CUDA and driver memory, and all nine MP4s.
Non-exact results are retained for review rather than aborting.
No production defaults are changed. A promising replay requires
end-to-end confirmation before adoption.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_vae_padding.py \
  --previous reference-results/performance-phase54-long-vae-profile-20270101-051759
```

### Phase 56: integrated implicit spatial padding

Phase 55 actual 97-frame latents showed that explicit channels-last
conversion alone had no speed benefit (0.997x warm). Implicit spatial
padding plus channels-last was bit-exact for all three prompts and
all repeats (identical float frames and decoded RGB24 hashes), with
1.040x median cold and 1.038x median warm speedups (~0.45–0.50 s saved
per decode) and 42 MiB less driver peak memory in isolated replay.

Move the exact replay implementation into a shared decoder helper and
enable it only through the opt-in `lingbot_vae_implicit_spatial_padding`
flag, requiring the existing SM70 mixed FP16 Conv3d path. The Phase 52
accepted preset remains unchanged. The Phase 56 candidate preset changes
only that flag. Compare fresh end-to-end Phase 52 controls and candidates
for all three 97-frame prompts, with alternating run order, verifying
all expected 33 causal Conv3d configurations, 192 expert stream calls,
decoded hashes, video metrics and per-stage timing. Archive all six
videos and telemetry. No additional GPU memory guard.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_vae_padding_video.py \
  --control reference-results/performance-phase44-long-r18-20261231-235515 \
  --previous reference-results/performance-phase55-long-vae-padding-20270101-053352
```

Phase 56 completed all six full 97-frame runs, with exact RGB24 hashes
for all 291 candidate frames and unchanged peak driver memory (29316 MiB).
VAE control vs candidate seconds: market 12.928576/12.559454,
fox 13.133155/12.448334, sailboat 13.049678/12.365237;
median paired speedup 1.055013x, median saved time 0.684441 s.
Median total speedup was 1.002360x, with substantial unrelated DiT timing
variation; do not attribute the full-generation variation to the VAE.
Adopt the exact improvement in the explicit accepted
`configs/lingbot_video/lingbot_video_v100_phase56.json` preset. Keep
older presets unchanged for reproducibility.

### Phase 57: packed FP16 causal history replay

Test one narrowly scoped preparation optimization on the accepted
Phase 56 decoder. Instead of casting each FP32 input/cache to FP16,
concatenating, padding and converting to channels-last, allocate the
final channels-last-3d FP16 temporal operand directly. Zero missing
history, copy the required cached suffix and copy current frames into
the corresponding slices (dtype conversion during copy). For zero
temporal padding convert dtype and layout together. Retain the exact
implicit spatial padding, Conv3d weight layout, FP16 computation and
FP32 output, leaving all other layers unchanged. The cache continues
to be maintained by the original model; the candidate never modifies it.

Compare against the accepted Phase 56 path in separate processes on
all three Phase 54 real 97-frame latent captures, with one cold and two
repeated decodes, raw frame deviation, decoded hashes, and CUDA/driver
memory. Validate Phase 56 video/config provenance. Save all six MP4s and
timings. No production behavior changes from this experimental candidate.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_vae_history.py \
  --captures reference-results/performance-phase54-long-vae-profile-20270101-051759 \
  --previous reference-results/performance-phase56-long-r18-vae-padding-20270101-162220
```

### Phase 58: integrated packed causal history

Phase 57 real-latent replay passed every quality check (bit-exact float
frames, all decoded RGB24 hashes, all repeats). Warm control/candidate
seconds were market 11.933/11.509, fox 11.959/11.489, sailboat
11.987/11.495; median speedups 1.038389x cold and 1.040933x warm.
Driver peak increased from 10144 to 10484 MiB during isolated VAE replay
(+340 MiB). The DiT peak is much higher; confirm integrated peak rather
than assuming the isolated memory increase is free.

Share the exact tested history-packing implementation in the production
VAE helper; opt-in `lingbot_vae_packed_history` requires the accepted
implicit spatial padding and SM70 mixed FP16 decoder path. Keep Phase 56
accepted preset unchanged. Phase 58 candidate preset differs only by the
new flag. Fresh full-video A/B for the three frozen 97-frame prompts;
require both 33-layer padding/history configuration evidence and
192 concurrent expert calls, decoded equality, timing and memory.
Keep actual videos and decoded deviation metrics even if rejected.
No additional VRAM guard or unrelated runtime changes.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_vae_history_video.py \
  --control reference-results/performance-phase56-long-r18-vae-padding-20270101-162220 \
  --previous reference-results/performance-phase57-long-vae-history-20270101-164509
```

Phase 58 completed six full-video runs. All 291 candidate frames matched
the Phase 56 decoded RGB24 hashes exactly. VAE control/candidate seconds:
market 12.424391/11.985951, fox 12.520389/11.922577, sailboat
12.461346/11.977332; median speedup 1.040411x, median saved 0.484014 s.
Peak driver VRAM unchanged at 29316 MiB. Median total speedup 0.996892x
is indistinguishable from run variation; unrelated DiT/initialization
timings varied substantially. Adopt the measured exact decoder improvement
in `configs/lingbot_video/lingbot_video_v100_phase58.json`.

### Phase 59: FP32 spatial upsampling channels-last replay

Phase 54 attributed ~1.42 s to the three spatial upsampling Conv2d
layers, mainly the final two (~1.34 s). Test an FP32 layout-only
candidate: convert only the three upsampling Conv2d weights to
channels-last, and convert the input to channels-last before the existing
nearest-exact upsampling (rather than converting the larger expanded
operand). Conv2d naturally uses channels-last weights and input;
the output can feed subsequent decoder layers in channels-last format.
Keep FP32 weights, inputs, outputs, nearest-neighbor math, and the
accepted Phase 58 packed Conv3d path. Leave the attention Conv2d modules
untouched. A different cuDNN algorithm/layout may change numerical
rounding, so do not assume equivalence.

Compare the fresh accepted Phase 58 VAE and candidate on all three real
97-frame Phase 54 final latent captures; one cold and two repeated
decodes per condition. Save raw-frame deviation, decoded hashes, timings,
peak GPU memory and all six videos. No production changes for the pilot.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python scripts/lingbot_video/benchmark_v100_vae_upsample_layout.py \
  --captures reference-results/performance-phase54-long-vae-profile-20270101-051759 \
  --previous reference-results/performance-phase58-long-r18-vae-history-20270101-165346
```

### Phase 59 outcome and Phase 60 quantization pilot

Phase 59 (FP32 VAE upsample layout) is rejected: all three 97-frame
prompts exhibit small raw and decoded output differences, with median cold
speedup 0.9995x and warm speedup 1.0008x. Retain Phase 58 production.
The uploaded archive lacked its closing ZIP directory, but the complete
embedded summary was recoverable.

Instead of requiring bit identity for every experimental optimization,
screen weight-only and W8A8 quantization of the routed expert bank. The FP16
routed experts alone occupy 1.125 GiB per block (54 GiB over 48 blocks).
Per contiguous 64 weights, compare FP16 with signed symmetric INT8,
signed symmetric packed INT4 and NF4, including a FP16 group scale.
The latter formats occupy about 27.84, 14.34 and 14.34 GiB respectively
across 48 hypothetical compressed expert banks, before other weights,
activations or expansion workspaces. Volta uses FP16 tensor-core GEMM
after native SM70 unpacking; this is not direct integer tensor-core GEMM.

Also compare W8A8: signed symmetric INT8 weights with one FP32 scale
per output channel, and signed INT8 activations with dynamic FP32
per-token scales. The same quantized input is shared for gate and up
projections; SwiGLU remains FP16 and its result is quantized again for
the down projection. Actual signed INT8 products accumulate into INT32
via cuBLAS GEMM (where supported) or a native tiled SM70 DP4A fallback.
No weight expansion into FP16 occurs before these GEMMs. Outputs are
rescaled to FP16 for the existing activation and combine. The test
records the integer backend used, checks native quantization and
integer GEMM against a small exact reference (including the fallback),
and includes activation quantization and output rescaling in both
resident and staged timings. W8A8 has no weight-unpack timing; its
compressed routed bank is about 0.564 GiB per block, 27.08 GiB across
48 blocks. This is not an INT8 Tensor Core path on V100. The diagnostic
still retains the original FP16 bank as metadata for the common MoE
wrapper, so its absolute peak memory cannot establish production
residency.

Phase 60 is further expanded to ten configurations:
FP16; INT8 G64; INT4 G64; NF4 G64; W8A8 channel/token; INT8
channelwise W8A16; and the four matched ConvRot variants (INT8
channelwise, INT8 G64, INT4 G64, W8A8 channel/token).
The ConvRot transform uses the WanGP regular normalized 4x4 Hadamard
Kronecker product, H256, on the input axis. The 2048-wide gate/up
and 768-wide down input dimensions are both multiples of 256. Rotate
weights in FP32 before quantizing; each comparison preserves the
same quantization scale layout and arithmetic as its plain control.
For W8A16 channelwise, this diagnostic unpacks scaled weights to
FP16 before the original FP16 GEMMs, rather than importing the
WanGP Candidate E unscaled-weight GEMM/FP32 epilogue. The goal is
to isolate rotation first, not claim a full optimized WanGP port.

The native SM70 rotation computes its four radix-4 stages in FP32.
Input activations are rotated once per original token before native
top-8 dispatch, with FP16 storage at that dispatch boundary. The
original routing choices and combine weights remain unchanged.
For down projection, rotate each expert's FP16 SwiGLU result; W8A8
then dynamically quantizes it before its actual INT8 GEMM. Standalone
input rotation timings are diagnostic only; complete resident/staged
timings include both input and down rotations. The replay tests the
native transform against the dense matching matrix on a full basis
and a multi-group sample. It reports quality and speed versus both
FP16 and the matched unrotated quant, without requiring bit identity.
No checkpoint conversion or production config changes are made here.

Phase 60 is a diagnostic, not a production integration. Reuse the three
authenticated real 97-frame Phase 50 routed captures. Keep routes,
FP16 activation function and two-stream scheduling fixed; W8A8 changes
the three expert GEMMs and adds dynamic activation quantization. Compare serialized
pinned CPU-to-GPU transfer, GPU unpack, resident execution and staged
execution (five timings each). Require fresh FP16 exactness; measure
quantized relative RMSE, cosine similarity, maximum error and repeatability
without requiring exactness. Offline weight encoding is excluded from inference timings.
The weight-only resident replay retains a full FP16 expansion buffer; it does not
establish actual model residency or overlap gains. One captured block
cannot establish video fidelity. Advance promising formats into a full
three-prompt video A/B, including measured end-to-end speed, VRAM,
decoded deviations and human review before adoption.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python \
  scripts/lingbot_video/benchmark_v100_moe_quants.py \
  --previous reference-results/performance-phase50-long-moe-packed-20270101-032314
```

### Phase 60 results and Phase 61 full-video pilot

Expanded Phase 60 completed on the three real 97-frame captures. FP16
replayed bit-exactly. All ten rows were finite and repeat-exact:

| Format | Median resident ms | Median staged ms | Paired staged speedup | Worst relative RMSE |
|---|---:|---:|---:|---:|
| FP16 | 48.75 | 160.38 | 1.000 | 0 |
| INT8 G64 | 53.89 | 111.43 | 1.440 | 0.006559 |
| ConvRot INT8 G64 | 57.74 | 115.61 | 1.388 | 0.006159 |
| INT4 G64 | 52.84 | 83.05 | 1.928 | 0.118351 |
| ConvRot INT4 G64 | 57.06 | 87.13 | 1.840 | 0.111114 |
| NF4 G64 | 53.13 | 82.96 | 1.933 | 0.098924 |
| INT8 channel | 54.26 | 110.03 | 1.463 | 0.009045 |
| ConvRot INT8 channel | 58.34 | 114.72 | 1.398 | 0.008072 |
| W8A8 | 90.22 | 147.08 | 1.089 | 0.030230 |
| ConvRot W8A8 | 94.79 | 151.34 | 1.055 | 0.010750 |

ConvRot improves every matched error but costs compute; W8A8 uses actual
cuBLAS signed integer GEMM and is too slow on V100 to advance. NF4
dominates both uniform INT4 variants in this replay (equal weight bytes,
better error and timing), but its full-video quality remains unknown.
INT8 G64 offers the lowest-error nonrotated candidate; ConvRot G64 has
slightly lower error at a cost; NF4 offers the aggressive memory option.

Phase 61 compares fresh Phase 58 FP16 plus these three candidates,
each on market, fox and sailboat (12 actual 97-frame videos). The pilot
quantizes after checkpoint loading and LoRA merging, before the first
DiT pass. All 48 routed banks receive the candidate approximation.
Keep 18 resident banks expanded in FP16 (offline expansion before upload).
For the other 30, retain only compact CPU codes/scales and reuse the
existing double-host packed DMA, expanding on the compute stream before
binding. ConvRot only changes routed-expert dispatch and down input, not
routing scores, shared experts, attention or VAE. Production is unchanged.
Preflight includes the extra expanded streamed expert bank.

Measure cold request times including one-time encoding and separately
compute a DiT estimate excluding explicitly logged encoding time (not
an actual warm-request benchmark). Report measured per-step PCIe volume,
FFN, driver VRAM, decoded metrics, and all videos on a comparison page;
nonidentical output is valid for evaluation but not automatically adopted.
The Phase 60 native library is hash-validated and reused. No increased
residency in this phase, no weight cache persisted.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python \
  scripts/lingbot_video/benchmark_v100_moe_quants_video.py \
  --control reference-results/performance-phase58-long-r18-vae-history-20270101-165346 \
  --previous reference-results/performance-phase60-long-moe-quants-20270101-192444
```

### Phase 60B — W8A16 FP32 post-GEMM channel scaling

Phase 60 channelwise ConvRot applied the FP32 channel scale before GEMM,
rounding the expanded weights to FP16. That did not test the architectural
advantage of the earlier WanGP Candidate E approach. Reopen the same
three authenticated real 97-frame captures, at five repeats per condition,
with a fresh exact FP16 and G64 anchor plus the following:

- Q8_0-like signed symmetric INT8 G32 (FP16 scale per 32), full-bank
  and bounded vector8 expansion. This is **not** a GGUF storage format or
  a benchmark of the WanGP GGUF kernel; scale granularity is the control.
- Plain and ConvRot channelwise INT8 pre-scaled FP16 controls.
- Plain and ConvRot channelwise INT8 postscale: expand the raw signed
  codes exactly to FP16, cuBLAS FP16 GEMM with FP32 compute and output,
  multiply by a single FP32 output-channel scale, then cast to FP16.
- Matched postscale with bounded vector8 conversion: one 3 MiB FP16
  projection workspace per worker, two workers, no expanded full bank.
  Reuse each scratch on its own stream. The common MoE wrapper gets only
  scalar-backed shape/dtype views; explicitly verify no hidden full bank.

This is ten conditions, no new video generation, all timing includes
rotation, conversion and postscale where applicable. Input rotation is
once before top-8 dispatch, down rotation after expert SwiGLU. The actual
cuBLAS API requests TensorOp; log fallback calls if default cuBLAS is
needed. Kernel instruction utilization is not verified without profiling.
A GPU test checks vector8 conversion and FP32-output GEMM on odd M with
an unscaled dot product above FP16 range, ensuring the epilogue scales
before the FP16 cast. Record paired resident/staged times, numerical
error, allocation peaks and logical weight expansion scratch. This is
bounded per-projection conversion, not fused tile loading within GEMM.
Production and Phase 61 remain unchanged pending results.

```bash
cd /opt/ai/lightx2v-reference
git fetch origin lingbot-v100-performance
git merge --ff-only origin/lingbot-v100-performance
/opt/ai/lightx2v-baseline/.venv/bin/python \
  scripts/lingbot_video/benchmark_v100_moe_postscale.py \
  --previous reference-results/performance-phase50-long-moe-packed-20270101-032314
```
