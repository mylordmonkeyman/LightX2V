// Exact sorted-route dispatch: vectorized copy and binary-search counts.
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kExperts = 128;
constexpr int kTop = 8;
constexpr int kVectors = 2048 * 2 / sizeof(uint4);
constexpr int kThreads = 128;

__device__ __forceinline__ int lower_bound(const int64_t* keys, int n, int expert) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (keys[mid] < expert) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__global__ void dispatch(const uint4* input, const int64_t* keys,
                         const int64_t* order, uint4* output,
                         int64_t* counts, int routes) {
    // The sorted expert IDs are already available from the same Torch sort.
    if (blockIdx.x == 0) {
        const int expert = threadIdx.x;
        counts[expert] = lower_bound(keys, routes, expert + 1) -
                         lower_bound(keys, routes, expert);
    }
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int warp_stride = gridDim.x * blockDim.x / 32;
    for (int row = warp; row < routes; row += warp_stride) {
        int token = lane == 0 ? int(order[row] / kTop) : 0;
        token = __shfl_sync(0xffffffff, token, 0);
        #pragma unroll
        for (int col = lane; col < kVectors; col += 32) {
            output[row * kVectors + col] = input[token * kVectors + col];
        }
    }
}
}

extern "C" int lingbot_v100_moe_dispatch(const void* input, const void* keys,
    const void* order, void* output, void* counts, int routes, cudaStream_t stream) {
    if (routes <= 0 || routes % kTop || routes > INT32_MAX / kVectors)
        return cudaErrorInvalidValue;
    const int blocks = (routes + 3) / 4 < 2048 ? (routes + 3) / 4 : 2048;
    dispatch<<<blocks, kThreads, 0, stream>>>(
        static_cast<const uint4*>(input), static_cast<const int64_t*>(keys),
        static_cast<const int64_t*>(order), static_cast<uint4*>(output),
        static_cast<int64_t*>(counts), routes);
    return cudaGetLastError();
}
