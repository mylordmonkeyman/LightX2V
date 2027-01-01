// Diagnostic SM70 weight-only grouped dequantization. One thread writes a
// contiguous half2; groups contain 64 weights and one FP16 scale.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

template<int Mode>
__global__ void unpack(const uint8_t* q, const __half* scales,
                       const float* table, __half2* dst, int64_t pairs) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < pairs; i += int64_t(gridDim.x) * blockDim.x) {
        float a, b;
        if (Mode == 0) {
            const int8_t* s = reinterpret_cast<const int8_t*>(q);
            a = float(s[2*i]);
            b = float(s[2*i+1]);
        } else {
            const uint8_t v = q[i];
            const int lo = v & 15, hi = v >> 4;
            if (Mode == 1) {
                a = float(lo - 7);
                b = float(hi - 7);
            } else {
                a = table[lo];
                b = table[hi];
            }
        }
        const float scale = __half2float(scales[i / 32]);
        dst[i] = __floats2half2_rn(a * scale, b * scale);
    }
}

extern "C" int lingbot_v100_moe_weight_dequant(
    const void* q, const void* scales, const void* table, void* dst,
    int64_t n, int mode, cudaStream_t stream) {
    if (n <= 0 || n % 64 || mode < 0 || mode > 2 ||
        !q || !scales || !dst || (mode == 2 && !table))
        return cudaErrorInvalidValue;
    const int64_t pairs = n / 2;
    const int blocks = int((pairs + 255) / 256 > 4096 ? 4096 : (pairs + 255) / 256);
    const auto* codes = static_cast<const uint8_t*>(q);
    const auto* s = static_cast<const __half*>(scales);
    const auto* t = static_cast<const float*>(table);
    auto* out = static_cast<__half2*>(dst);
    if (mode == 0) unpack<0><<<blocks, 256, 0, stream>>>(codes, s, t, out, pairs);
    if (mode == 1) unpack<1><<<blocks, 256, 0, stream>>>(codes, s, t, out, pairs);
    if (mode == 2) unpack<2><<<blocks, 256, 0, stream>>>(codes, s, t, out, pairs);
    return cudaGetLastError();
}
