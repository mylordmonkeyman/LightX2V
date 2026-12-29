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
