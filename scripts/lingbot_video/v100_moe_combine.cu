// Standalone SM70 replay pilot. No change to production dispatch or GEMMs.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kHidden = 2048;
constexpr int kTop = 8;
constexpr int kThreads = 256;

__global__ void invert(const int64_t* order, int* inverse, int routes) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < routes) inverse[order[i]] = i;
}

// Four alternative FP32 reduction orders. No atomic accumulation or
// conversion to FP16 until the complete weighted sum has been calculated.
template<int Mode>
__device__ __forceinline__ float reduce(const float (&x)[kTop], const float (&s)[kTop]) {
    if (Mode == 0) {
        float sum = 0.f;
        #pragma unroll
        for (int r = 0; r < kTop; ++r) sum = __fmaf_rn(x[r], s[r], sum);
        return sum;
    }
    if (Mode == 1) {
        float sum = 0.f;
        #pragma unroll
        for (int r = 0; r < kTop; ++r) sum = __fadd_rn(sum, __fmul_rn(x[r], s[r]));
        return sum;
    }
    if (Mode == 2) {
        float p[kTop];
        #pragma unroll
        for (int r = 0; r < kTop; ++r) p[r] = __fmul_rn(x[r], s[r]);
        return __fadd_rn(__fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3])),
                         __fadd_rn(__fadd_rn(p[4], p[5]), __fadd_rn(p[6], p[7])));
    }
    float p[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) p[r] = __fmaf_rn(x[r+4], s[r+4], __fmul_rn(x[r], s[r]));
    return __fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3]));
}

template<int Mode>
__global__ void combine(const half2* permuted, const int* inverse,
                        const float* scales, half2* result) {
    const int token = blockIdx.x;
    __shared__ int row[kTop];
    __shared__ float scale[kTop];
    if (threadIdx.x < kTop) {
        row[threadIdx.x] = inverse[token * kTop + threadIdx.x];
        scale[threadIdx.x] = scales[token * kTop + threadIdx.x];
    }
    __syncthreads();
    float s[kTop];
    #pragma unroll
    for (int r = 0; r < kTop; ++r) s[r] = scale[r];
    #pragma unroll
    for (int col = 0; col < kHidden / 2 / kThreads; ++col) {
        const int i = threadIdx.x + col * kThreads;
        float lo[kTop], hi[kTop];
        #pragma unroll
        for (int r = 0; r < kTop; ++r) {
            const float2 v = __half22float2(permuted[row[r] * (kHidden / 2) + i]);
            lo[r] = v.x;
            hi[r] = v.y;
        }
        result[token * (kHidden / 2) + i] =
            __floats2half2_rn(reduce<Mode>(lo, s), reduce<Mode>(hi, s));
    }
}
} // namespace

extern "C" int lingbot_v100_combine(
    const void* permuted, const void* order, const void* scales,
    void* inverse, void* output, int tokens, int mode, cudaStream_t stream) {
    if (tokens <= 0 || tokens > INT32_MAX / (kTop * (kHidden / 2)) || mode < 0 || mode > 3)
        return cudaErrorInvalidValue;
    const int routes = tokens * kTop;
    invert<<<(routes + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<const int64_t*>(order), static_cast<int*>(inverse), routes);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    const auto* values = static_cast<const half2*>(permuted);
    const auto* rows = static_cast<const int*>(inverse);
    const auto* weights = static_cast<const float*>(scales);
    auto* result = static_cast<half2*>(output);
    switch (mode) {
        case 0: combine<0><<<tokens, kThreads, 0, stream>>>(values, rows, weights, result); break;
        case 1: combine<1><<<tokens, kThreads, 0, stream>>>(values, rows, weights, result); break;
        case 2: combine<2><<<tokens, kThreads, 0, stream>>>(values, rows, weights, result); break;
        case 3: combine<3><<<tokens, kThreads, 0, stream>>>(values, rows, weights, result); break;
    }
    return cudaGetLastError();
}
