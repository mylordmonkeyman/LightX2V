// Keep the original FP32 RMS reduction in Torch. Fuse the remaining
// FP32 normalizing multiplications, FP16 rounding and modulation.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kPairs = 1024;
constexpr int kThreads = 256;
constexpr int kBlocks = 1280;

template<bool Residual>
__global__ void rms_modulation(const half2* input, const float* inv_rms,
                               const float2* weight, const float2* scale,
                               const void* other, half2* output, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        const int col = i % kPairs;
        const float inv = inv_rms[i / kPairs];
        const float2 x = __half22float2(input[i]);
        const float2 w = weight[col];
        const float2 s = scale[col];
        // RMSWeightFP32.apply returns the input dtype after multiplying
        // the FP32 normalized input by the FP32 weight.
        float lo = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x.x, inv), w.x)));
        float hi = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x.y, inv), w.y)));
        lo = __fmul_rn(lo, s.x);
        hi = __fmul_rn(hi, s.y);
        if (Residual) {
            const float2 h = __half22float2(static_cast<const half2*>(other)[i]);
            lo = __fadd_rn(h.x, __half2float(__float2half_rn(lo)));
            hi = __fadd_rn(h.y, __half2float(__float2half_rn(hi)));
        } else {
            const float2 shift = static_cast<const float2*>(other)[col];
            lo = __fadd_rn(lo, shift.x);
            hi = __fadd_rn(hi, shift.y);
        }
        output[i] = __floats2half2_rn(lo, hi);
    }
}
} // namespace

extern "C" int lingbot_v100_rms_modulation(
    const void* input, const void* inv_rms, const void* weight,
    const void* scale, const void* other, void* output,
    int tokens, int residual, cudaStream_t stream) {
    if (tokens <= 0 || tokens > INT32_MAX / (2 * kPairs) ||
        (residual != 0 && residual != 1))
        return cudaErrorInvalidValue;
    const int count = tokens * kPairs;
    const int needed = (count + kThreads - 1) / kThreads;
    const int blocks = needed < kBlocks ? needed : kBlocks;
    if (residual)
        rms_modulation<true><<<blocks, kThreads, 0, stream>>>(
            static_cast<const half2*>(input), static_cast<const float*>(inv_rms),
            static_cast<const float2*>(weight), static_cast<const float2*>(scale),
            other, static_cast<half2*>(output), count);
    else
        rms_modulation<false><<<blocks, kThreads, 0, stream>>>(
            static_cast<const half2*>(input), static_cast<const float*>(inv_rms),
            static_cast<const float2*>(weight), static_cast<const float2*>(scale),
            other, static_cast<half2*>(output), count);
    return cudaGetLastError();
}
