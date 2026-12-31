// SM70: fuse the RMS epilogue, its half-rounding boundary and complex RoPE.
// Explicitly test alternative FP32 multiply/add contraction orders against
// the installed PyTorch CUDA binary; do not assume its compiler selected one.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kThreads = 256;
constexpr int kBlocks = 1280;
constexpr int kPairsPerHead = 64;
constexpr int kPairsPerToken = 1024;

template<int Mode>
__device__ float sum_products(float a, float b, float c, float d) {
    if (Mode == 0)
        return __fadd_rn(__fmul_rn(a, b), __fmul_rn(c, d));
    if (Mode == 1)
        return __fmaf_rn(a, b, __fmul_rn(c, d));
    return __fmaf_rn(c, d, __fmul_rn(a, b));
}

template<int Real, int Imag>
__global__ void qk_rope(const half2* input, const float* inverse,
                        const float2* weight, const float2* freqs,
                        half2* output, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        const int col = i % kPairsPerHead;
        const float inv = inverse[i / kPairsPerHead];
        const float2 x = __half22float2(input[i]);
        const float2 w = weight[col];
        const float2 f = freqs[(i / kPairsPerToken) * kPairsPerHead + col];
        const float lo = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x.x, inv), w.x)));
        const float hi = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x.y, inv), w.y)));
        const float real = sum_products<Real>(lo, f.x, -hi, f.y);
        const float imag = sum_products<Imag>(lo, f.y, hi, f.x);
        output[i] = __floats2half2_rn(real, imag);
    }
}
} // namespace

extern "C" int lingbot_v100_qk_rope(
    const void* input, const void* inverse, const void* weight,
    const void* freqs, void* output, int tokens, int mode, cudaStream_t stream) {
    if (tokens <= 0 || tokens > INT32_MAX / (2 * kPairsPerToken) ||
        mode < 0 || mode > 8)
        return cudaErrorInvalidValue;
    const int count = tokens * kPairsPerToken;
    const int needed = (count + kThreads - 1) / kThreads;
    const int blocks = needed < kBlocks ? needed : kBlocks;
#define LAUNCH(R, I) qk_rope<R, I><<<blocks, kThreads, 0, stream>>>( \
    static_cast<const half2*>(input), static_cast<const float*>(inverse), \
    static_cast<const float2*>(weight), static_cast<const float2*>(freqs), \
    static_cast<half2*>(output), count)
    switch (mode) {
        case 0: LAUNCH(0, 0); break;
        case 1: LAUNCH(0, 1); break;
        case 2: LAUNCH(0, 2); break;
        case 3: LAUNCH(1, 0); break;
        case 4: LAUNCH(1, 1); break;
        case 5: LAUNCH(1, 2); break;
        case 6: LAUNCH(2, 0); break;
        case 7: LAUNCH(2, 1); break;
        case 8: LAUNCH(2, 2); break;
    }
#undef LAUNCH
    return cudaGetLastError();
}
