// SM70: fuse exact-order RMS variance, inverse RMS and modulation.
// One warp per 2048-wide token. Retain the FP16 input across the reduction,
// and preserve both half-rounding boundaries of the reference epilogues.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;
constexpr int kBlocks = 4096;
constexpr int kPairs = 1024;
constexpr int kGroups = 16;

template<bool Residual>
__device__ half2 epilogue(half2 raw, float inv, float2 w, float2 s,
                          const void* other, int col, int offset) {
    const float2 x = __half22float2(raw);
    float lo = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x.x, inv), w.x)));
    float hi = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x.y, inv), w.y)));
    lo = __fmul_rn(lo, s.x);
    hi = __fmul_rn(hi, s.y);
    if (Residual) {
        const float2 h = __half22float2(static_cast<const half2*>(other)[offset]);
        lo = __fadd_rn(h.x, __half2float(__float2half_rn(lo)));
        hi = __fadd_rn(h.y, __half2float(__float2half_rn(hi)));
    } else {
        const float2 shift = static_cast<const float2*>(other)[col];
        lo = __fadd_rn(lo, shift.x);
        hi = __fadd_rn(hi, shift.y);
    }
    return __floats2half2_rn(lo, hi);
}

template<bool Residual>
__global__ void rms_full(const half2* input, const float2* weight,
                         const float2* scale, const void* other,
                         half2* output, int rows, float eps) {
    const int lane = threadIdx.x % 32;
    for (int row = blockIdx.x * kWarps + threadIdx.x / 32;
         row < rows; row += gridDim.x * kWarps) {
        half2 saved[2 * kGroups];
        float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
        #pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            const int col = (lane + g * 32) * 2;
            const half2 xh = input[row * kPairs + col];
            const half2 yh = input[row * kPairs + col + 1];
            saved[g * 2] = xh;
            saved[g * 2 + 1] = yh;
            const float2 x = __half22float2(xh);
            const float2 y = __half22float2(yh);
            a = __fadd_rn(a, __fmul_rn(x.x, x.x));
            b = __fadd_rn(b, __fmul_rn(x.y, x.y));
            c = __fadd_rn(c, __fmul_rn(y.x, y.x));
            d = __fadd_rn(d, __fmul_rn(y.y, y.y));
        }
        float sum = __fadd_rn(__fadd_rn(__fadd_rn(a, b), c), d);
        #pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1)
            sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, stride));
        sum = __shfl_sync(0xffffffff, sum, 0);
        const float inv = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.0f / 2048), eps));
        #pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            const int col = (lane + g * 32) * 2;
            const int offset = row * kPairs + col;
            output[offset] = epilogue<Residual>(saved[g * 2], inv, weight[col], scale[col], other, col, offset);
            output[offset + 1] = epilogue<Residual>(saved[g * 2 + 1], inv, weight[col + 1], scale[col + 1], other, col + 1, offset + 1);
        }
    }
}
} // namespace

extern "C" int lingbot_v100_rms_full(
    const void* input, const void* weight, const void* scale,
    const void* other, void* output, int rows, int residual,
    float eps, cudaStream_t stream) {
    if (rows < 16 || rows > INT32_MAX / (4 * 2048) ||
        (residual != 0 && residual != 1))
        return cudaErrorInvalidValue;
    const int needed = (rows + kWarps - 1) / kWarps;
    const int blocks = needed < kBlocks ? needed : kBlocks;
    if (residual)
        rms_full<true><<<blocks, kThreads, 0, stream>>>(
            static_cast<const half2*>(input), static_cast<const float2*>(weight),
            static_cast<const float2*>(scale), other, static_cast<half2*>(output), rows, eps);
    else
        rms_full<false><<<blocks, kThreads, 0, stream>>>(
            static_cast<const half2*>(input), static_cast<const float2*>(weight),
            static_cast<const float2*>(scale), other, static_cast<half2*>(output), rows, eps);
    return cudaGetLastError();
}
