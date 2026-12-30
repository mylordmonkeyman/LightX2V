# 1CatRT dense attention for LightX2V (Volta SM70)

This is the minimal standalone source bundle used by LingBot's eager
FP16 D128 attention backend. It does **not** include the 1CatRT engine,
model weights, other kernels, or NVIDIA binaries.

## Upstream provenance and license

- Upstream: [1CatAI/1CatRT](https://github.com/1CatAI/1CatRT).
- Pinned revision: [547dec64de6f73bc59f0636633664bb7e92a0b03](https://github.com/1CatAI/1CatRT/tree/547dec64de6f73bc59f0636633664bb7e92a0b03).
- Original kernel: [csrc/sm70/kernels/vision/dense_flash_attn.cu](csrc/sm70/kernels/vision/dense_flash_attn.cu), unchanged; upstream blob SHA-1 `dcb8c6544e8c5933cfac2052597b08cadaccc620`.
- Copyright (c) 2025-2026 1CatAI and contributors.
- [LICENSE](LICENSE) (MITNC-1.0, SPDX LicenseRef-MITNC-1.0), [NOTICE](NOTICE),
  [Chinese license translation](LICENSE.zh-CN.md), and
  [Apache-2.0 third-party license](LICENSES/Apache-2.0.txt) are copied verbatim
  from the pinned revision. The announcements are included for license context.
- MITNC-1.0 permits use, modification, commercial use and redistribution
  subject to its conditions, including the Section 2 exclusion and
  flow-down. It is not the standard MIT or Apache-2.0 license. Retain
  the original license, notices and restrictions when redistributing this
  bundle or derivatives. The original LightX2V license is unchanged.
  The upstream NOTICE covers the full 1CatRT project; many of the
  components listed there are not present in this subset.

The files `bridge.cu` and `csrc/sm70/kernels/common/sm70_common.cuh`
are LightX2V integration files, not copies of the upstream common header.
They supply only the C ABI and CUDA launch status/types required by the
unmodified kernel. The integration uses the same compile flags and
input/output layout as the Phase 7–11 benchmarks.

## Build from this checkout

From the LightX2V repository root, using a CUDA 12 toolkit that supports
`sm_70` (the tested toolkit was 12.9):

```bash
CUDA_HOME=/usr/local/cuda-12.9 bash scripts/lingbot_video/build_onecat_attention.sh
```

The script builds the local shared library at
`third_party/onecatrt/build/libonecat_dense.so`. It is not tracked in Git.
No separate 1CatRT clone, Python package, or cache setup is required.
The build uses a locally installed CUDA toolkit, not bundled proprietary
CUDA binaries.

The default LingBot performance configuration uses the in-tree Python adapter
`lightx2v.models.networks.lingbot_video.infer.onecat_adapter:attention` on
supported V100 hardware after the library is built. The native and chunked
SDPA choices remain available, and the automatic mode warns and falls back
if the optional library cannot load. Arbitrary external adapters can still be
selected explicitly via the operator's environment. CUDA Graphs are not
used by this vendored eager adapter.

To test the in-tree adapter without loading the model:

```bash
PYTHONPATH="$PWD" python scripts/lingbot_video/benchmark_v100_attention.py \
  --backend onecat
```

For the real tensor replay add
`--capture reference-results/performance-phase8/attention.pt`, if present.

The source revision and kernel are the same as the previously measured
58.84 ms real-input replay. Rebuilding and testing on the actual V100 is
required to verify parity and performance of this packaging change.
