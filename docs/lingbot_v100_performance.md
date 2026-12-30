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
