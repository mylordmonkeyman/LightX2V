// Fuse score correction and exact two-largest group sum; retain Torch top-k.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace {
constexpr int kExperts = 128;
constexpr int kGroupWidth = 32;
constexpr int kThreads = 256;

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    return v;
}

__global__ void group_scores(const float* scores, const float* bias,
                             float* corrected, float* groups, int tokens) {
    const int group_row = (blockIdx.x * blockDim.x + threadIdx.x) / kGroupWidth;
    if (group_row >= tokens * 4) return;
    const int lane = threadIdx.x & 31;
    const int i = group_row * kGroupWidth + lane;
    const float v = __fadd_rn(scores[i], bias[i % kExperts]);
    corrected[i] = v;
    const unsigned nan_lanes = __ballot_sync(0xffffffff, isnan(v));
    const float largest = warp_max(v);
    // Remove exactly one winning lane, not every equal value.
    const unsigned winners = __ballot_sync(0xffffffff, v == largest);
    const int winner = __ffs(winners) - 1;
    const float second = warp_max(lane == winner ? -CUDART_INF_F : v);
    if (lane == 0)
        groups[group_row] = nan_lanes ? CUDART_NAN_F : __fadd_rn(largest, second);
}

__global__ void mask_groups(float* corrected, const int64_t* selected, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * kExperts) return;
    const int token = i / kExperts;
    const int group = (i % kExperts) / kGroupWidth;
    if (group != selected[2 * token] && group != selected[2 * token + 1])
        corrected[i] = -CUDART_INF_F;
}
}

extern "C" int lingbot_v100_router_groups(
    const void* scores, const void* bias, void* corrected, void* groups,
    int tokens, cudaStream_t stream) {
    if (tokens <= 0 || tokens > INT32_MAX / kExperts) return cudaErrorInvalidValue;
    group_scores<<<(tokens * kExperts + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<const float*>(scores), static_cast<const float*>(bias),
        static_cast<float*>(corrected), static_cast<float*>(groups), tokens);
    return cudaGetLastError();
}

extern "C" int lingbot_v100_router_mask(
    void* corrected, const void* selected, int tokens, cudaStream_t stream) {
    if (tokens <= 0 || tokens > INT32_MAX / kExperts) return cudaErrorInvalidValue;
    mask_groups<<<(tokens * kExperts + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<float*>(corrected), static_cast<const int64_t*>(selected), tokens);
    return cudaGetLastError();
}
