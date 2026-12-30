// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// LightX2V standalone C ABI bridge for the vendored 1CatRT SM70 kernel.
// Compile one translation unit; do not alter the upstream kernel source.
#include "csrc/sm70/kernels/vision/dense_flash_attn.cu"

extern "C" int lingbot_onecat_forward(
    const void* q, const void* k, const void* v, void* out,
    int batch, int seq, int heads, int dim, int device,
    void* stream) {
    return onecat::vision_detail::launch_dense_flash_sdpa(
        static_cast<const __half*>(q),
        static_cast<const __half*>(k),
        static_cast<const __half*>(v),
        static_cast<__half*>(out),
        batch, seq, heads, dim, false, device,
        reinterpret_cast<cudaStream_t>(stream));
}
