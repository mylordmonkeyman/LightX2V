// SM70: whole Q/K RMS and interleaved RoPE in one launch.
// Arithmetic matches Phase 36 variance and the validated mode-4 RoPE.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kBlocks = 4096;
constexpr int kHeads = 16;
constexpr int kPairs = 64;

__device__ half2 rotate(float2 x, float2 w, float inv, float2 f) {
    const float lo = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x.x, inv), w.x)));
    const float hi = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x.y, inv), w.y)));
    return __floats2half2_rn(
        __fmaf_rn(lo, f.x, __fmul_rn(-hi, f.y)),
        __fmaf_rn(lo, f.y, __fmul_rn(hi, f.x)));
}

__global__ void qk_full(const half2* q, const half2* k,
                        const float2* qw, const float2* kw,
                        const float2* freqs, half2* qo, half2* ko,
                        int heads, float qeps, float keps) {
    const int lane = threadIdx.x % 32;
    for (int row = blockIdx.x * kWarps + threadIdx.x / 32;
         row < 2 * heads; row += gridDim.x * kWarps) {
        const bool is_q = row < heads;
        const int h = is_q ? row : row - heads;
        const int j = lane * 2;
        const half2* input = (is_q ? q : k) + h * kPairs + j;
        half2* out = (is_q ? qo : ko) + h * kPairs + j;
        const float2* weight = (is_q ? qw : kw) + j;
        const float2* f = freqs + (h / kHeads) * kPairs + j;
        const float2 x = __half22float2(input[0]);
        const float2 y = __half22float2(input[1]);
        float sum = __fadd_rn(__fadd_rn(__fadd_rn(
            __fmul_rn(x.x, x.x), __fmul_rn(x.y, x.y)),
            __fmul_rn(y.x, y.x)), __fmul_rn(y.y, y.y));
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
        sum = __shfl_sync(0xffffffff, sum, 0);
        const float inv = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.0f / 128), is_q ? qeps : keps));
        out[0] = rotate(x, weight[0], inv, f[0]);
        out[1] = rotate(y, weight[1], inv, f[1]);
    }
}
} // namespace

extern "C" int lingbot_v100_qk_full(
    const void* q, const void* k, const void* qw, const void* kw,
    const void* freqs, void* qo, void* ko, int tokens,
    float qeps, float keps, cudaStream_t stream) {
    if (tokens <= 0 || tokens > INT32_MAX / 4096)
        return cudaErrorInvalidValue;
    const int heads = tokens * kHeads;
    const int needed = (2 * heads + kWarps - 1) / kWarps;
    const int blocks = needed < kBlocks ? needed : kBlocks;
    qk_full<<<blocks, kThreads, 0, stream>>>(
        static_cast<const half2*>(q), static_cast<const half2*>(k),
        static_cast<const float2*>(qw), static_cast<const float2*>(kw),
        static_cast<const float2*>(freqs), static_cast<half2*>(qo),
        static_cast<half2*>(ko), heads, qeps, keps);
    return cudaGetLastError();
}
