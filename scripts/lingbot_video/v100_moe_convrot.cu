// WanGP-compatible normalized regular Hadamard, H4 kron H4 kron H4
// kron H4. A 256-wide group is independent, and all math is FP32.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ inline float as_float(float v) { return v; }
__device__ inline float as_float(__half v) { return __half2float(v); }
__device__ inline void store(float* dst, float v) { *dst = v; }
__device__ inline void store(__half* dst, float v) { *dst = __float2half_rn(v); }

template<typename Src, typename Dst>
__global__ void rotate256(const Src* src, Dst* dst) {
    const int t = threadIdx.x;
    const int64_t index = int64_t(blockIdx.x) * 256 + t;
    float v = as_float(src[index]);
    // Stages with stride 1 and 4 are entirely within each warp.
    #pragma unroll
    for (int stride = 1; stride <= 4; stride *= 4) {
        const int lane = t & 31;
        const int digit = (t / stride) & 3;
        const int base = lane - digit * stride;
        const float a = __shfl_sync(0xffffffff, v, base);
        const float b = __shfl_sync(0xffffffff, v, base + stride);
        const float c = __shfl_sync(0xffffffff, v, base + 2 * stride);
        const float d = __shfl_sync(0xffffffff, v, base + 3 * stride);
        const float neg = digit == 0 ? d : digit == 1 ? c : digit == 2 ? b : a;
        v = ((a + b) + (c + d)) - 2.f * neg;
    }
    __shared__ float values[256];
    #pragma unroll
    for (int stride = 16; stride <= 64; stride *= 4) {
        values[t] = v;
        __syncthreads();
        const int digit = (t / stride) & 3;
        const int base = t - digit * stride;
        const float a = values[base], b = values[base + stride];
        const float c = values[base + 2 * stride], d = values[base + 3 * stride];
        const float neg = digit == 0 ? d : digit == 1 ? c : digit == 2 ? b : a;
        v = ((a + b) + (c + d)) - 2.f * neg;
        __syncthreads();
    }
    store(dst + index, v * 0.0625f);
}

extern "C" int lingbot_convrot256(const void* src, void* dst, int64_t numel,
                                  int fp32_out, cudaStream_t stream) {
    if (numel <= 0 || numel % 256 || numel / 256 > 2147483647LL)
        return cudaErrorInvalidValue;
    const int groups = int(numel / 256);
    if (fp32_out)
        rotate256<<<groups, 256, 0, stream>>>(static_cast<const __half*>(src),
            static_cast<float*>(dst));
    else
        rotate256<<<groups, 256, 0, stream>>>(static_cast<const __half*>(src),
            static_cast<__half*>(dst));
    return cudaGetLastError();
}

__global__ void unpack_channel(const int8_t* codes, const float* scale, __half* out,
                               int64_t count, int k) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(gridDim.x) * blockDim.x)
        out[i] = __float2half_rn(float(codes[i]) * scale[i / k]);
}
extern "C" int lingbot_unpack_channel(const void* codes, const void* scale, void* out,
                                      int64_t count, int k, cudaStream_t stream) {
    if (count <= 0 || k <= 0 || count % k) return cudaErrorInvalidValue;
    const int blocks = int((count + 255) / 256 > 4096 ? 4096 : (count + 255) / 256);
    unpack_channel<<<blocks, 256, 0, stream>>>(static_cast<const int8_t*>(codes),
        static_cast<const float*>(scale), static_cast<__half*>(out), count, k);
    return cudaGetLastError();
}
