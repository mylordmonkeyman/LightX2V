// Fuse FP16 square and FP32 mean for contiguous 128/2048-wide rows.
// Match the PyTorch 2.10 CUDA mean launch for >=16 output rows:
// four independent lane accumulators over contiguous groups of four,
// merge in component order, then shuffle down 16,8,4,2,1.
// Keep rsqrt and eps addition in Torch.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kBlocks = 4096;

template<int Width>
__global__ void mean_square(const half2* input, float* output, int rows) {
    const int lane = threadIdx.x % 32;
    for (int row = blockIdx.x * kWarps + threadIdx.x / 32;
         row < rows; row += gridDim.x * kWarps) {
        const half2* base = input + row * (Width / 2);
        float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
        #pragma unroll
        for (int group = lane; group < Width / 4; group += 32) {
            const float2 x = __half22float2(base[group * 2]);
            const float2 y = __half22float2(base[group * 2 + 1]);
            a = __fadd_rn(a, __fmul_rn(x.x, x.x));
            b = __fadd_rn(b, __fmul_rn(x.y, x.y));
            c = __fadd_rn(c, __fmul_rn(y.x, y.x));
            d = __fadd_rn(d, __fmul_rn(y.y, y.y));
        }
        float value = __fadd_rn(__fadd_rn(__fadd_rn(a, b), c), d);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            value = __fadd_rn(value, __shfl_down_sync(0xffffffff, value, offset));
        if (lane == 0)
            output[row] = __fmul_rn(value, 1.0f / Width);
    }
}
} // namespace

extern "C" int lingbot_v100_rms_variance(
    const void* input, void* output, int rows, int width, cudaStream_t stream) {
    if ((width != 128 && width != 2048) || rows < 16 ||
        rows > INT32_MAX / (4 * width))
        return cudaErrorInvalidValue;
    const int needed = (rows + kWarps - 1) / kWarps;
    const int blocks = needed < kBlocks ? needed : kBlocks;
    if (width == 128)
        mean_square<128><<<blocks, kThreads, 0, stream>>>(
            static_cast<const half2*>(input), static_cast<float*>(output), rows);
    else
        mean_square<2048><<<blocks, kThreads, 0, stream>>>(
            static_cast<const half2*>(input), static_cast<float*>(output), rows);
    return cudaGetLastError();
}
