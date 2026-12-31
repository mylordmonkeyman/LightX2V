// Preserve the two FP16 rounding boundaries of projected * F.silu(gate).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void swiglu_inplace(__half* projected, const __half* gate, int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += int64_t(gridDim.x) * blockDim.x) {
        const float x = __half2float(gate[i]);
        const __half silu = __float2half_rn(x / (1.0f + expf(-x)));
        projected[i] = __float2half_rn(__fmul_rn(__half2float(projected[i]), __half2float(silu)));
    }
}
extern "C" int lingbot_v100_moe_activation(void* projected, const void* gate, int64_t n, cudaStream_t stream) {
    if (n <= 0) return cudaErrorInvalidValue;
    const int blocks = int((n + 255) / 256 > 1024 ? 1024 : (n + 255) / 256);
    swiglu_inplace<<<blocks, 256, 0, stream>>>(static_cast<__half*>(projected), static_cast<const __half*>(gate), n);
    return cudaGetLastError();
}
