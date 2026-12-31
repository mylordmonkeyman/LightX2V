// Fuse the FP32 RMS epilogue with the cast back to float for complex RoPE.
// Retain the reference's intermediate half rounding.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kThreads = 256;
constexpr int kBlocks = 1280;
constexpr int kPairsPerHead = 64;
constexpr int kPairsPerToken = 1024;

__global__ void qk_norm(const half2* input, const float* inverse,
                        const float2* weight, float2* output, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        const float inv = inverse[i / kPairsPerHead];
        const float2 x = __half22float2(input[i]);
        const float2 w = weight[i % kPairsPerHead];
        const float lo = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x.x, inv), w.x)));
        const float hi = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x.y, inv), w.y)));
        output[i] = make_float2(lo, hi);
    }
}
} // namespace

extern "C" int lingbot_v100_qk_norm(
    const void* input, const void* inverse, const void* weight,
    void* output, int tokens, cudaStream_t stream) {
    if (tokens <= 0 || tokens > INT32_MAX / (2 * kPairsPerToken))
        return cudaErrorInvalidValue;
    const int count = tokens * kPairsPerToken;
    const int needed = (count + kThreads - 1) / kThreads;
    const int blocks = needed < kBlocks ? needed : kBlocks;
    qk_norm<<<blocks, kThreads, 0, stream>>>(
        static_cast<const half2*>(input), static_cast<const float*>(inverse),
        static_cast<const float2*>(weight), static_cast<float2*>(output), count);
    return cudaGetLastError();
}
