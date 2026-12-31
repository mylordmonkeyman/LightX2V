// SM70: fuse half-to-float conversion and square, retaining the exact
// contiguous FP32 squared tensor for the existing Torch mean reduction.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kThreads = 256;
constexpr int kBlocks = 1280;

__global__ void square_fp32(const half2* input, float2* output, int pairs) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < pairs;
         i += blockDim.x * gridDim.x) {
        const float2 x = __half22float2(input[i]);
        output[i] = make_float2(__fmul_rn(x.x, x.x), __fmul_rn(x.y, x.y));
    }
}
} // namespace

extern "C" int lingbot_v100_rms_square(
    const void* input, void* output, int tokens, cudaStream_t stream) {
    if (tokens <= 0 || tokens > INT32_MAX / 2048)
        return cudaErrorInvalidValue;
    const int pairs = tokens * 1024;
    const int needed = (pairs + kThreads - 1) / kThreads;
    const int blocks = needed < kBlocks ? needed : kBlocks;
    square_fp32<<<blocks, kThreads, 0, stream>>>(
        static_cast<const half2*>(input), static_cast<float2*>(output), pairs);
    return cudaGetLastError();
}
