// SM70 elementwise fusion. Keep PyTorch's separate FP32 operations and
// explicitly round the gated product to FP16 before residual addition.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kPairs = 1024;
constexpr int kThreads = 256;
constexpr int kBlocks = 1280;

template<bool Residual>
__global__ void modulation(const half2* norm, const float2* scale,
                           const void* other, half2* output, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        const int col = i % kPairs;
        const float2 n = __half22float2(norm[i]);
        const float2 s = scale[col];
        float lo = __fmul_rn(n.x, s.x);
        float hi = __fmul_rn(n.y, s.y);
        if (Residual) {
            const float2 x = __half22float2(static_cast<const half2*>(other)[i]);
            lo = __fadd_rn(x.x, __half2float(__float2half_rn(lo)));
            hi = __fadd_rn(x.y, __half2float(__float2half_rn(hi)));
        } else {
            const float2 shift = static_cast<const float2*>(other)[col];
            lo = __fadd_rn(lo, shift.x);
            hi = __fadd_rn(hi, shift.y);
        }
        output[i] = __floats2half2_rn(lo, hi);
    }
}
} // namespace

extern "C" int lingbot_v100_modulation(
    const void* norm, const void* scale, const void* other, void* output,
    int tokens, int residual, cudaStream_t stream) {
    if (tokens <= 0 || tokens > INT32_MAX / (2 * kPairs) ||
        (residual != 0 && residual != 1))
        return cudaErrorInvalidValue;
    const int count = tokens * kPairs;
    const int needed = (count + kThreads - 1) / kThreads;
    const int blocks = needed < kBlocks ? needed : kBlocks;
    if (residual)
        modulation<true><<<blocks, kThreads, 0, stream>>>(
            static_cast<const half2*>(norm), static_cast<const float2*>(scale),
            other, static_cast<half2*>(output), count);
    else
        modulation<false><<<blocks, kThreads, 0, stream>>>(
            static_cast<const half2*>(norm), static_cast<const float2*>(scale),
            other, static_cast<half2*>(output), count);
    return cudaGetLastError();
}
