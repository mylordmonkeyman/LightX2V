// Exact SiLU lookup indexed by all FP16 bit patterns; no approximated exp.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void swiglu_lut(__half* projected, const unsigned short* gate,
                           const unsigned short* table, int64_t n) {
    auto* values = reinterpret_cast<__half2*>(projected);
    const auto* gates = reinterpret_cast<const ushort2*>(gate);
    const int64_t pairs = n / 2;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < pairs; i += int64_t(gridDim.x) * blockDim.x) {
        const ushort2 bits = gates[i];
        const __half2 silu = __halves2half2(
            __ushort_as_half(__ldg(table + bits.x)),
            __ushort_as_half(__ldg(table + bits.y)));
        values[i] = __hmul2(values[i], silu);
    }
    if ((n & 1) && blockIdx.x == 0 && threadIdx.x == 0)
        projected[n - 1] = __hmul(projected[n - 1], __ushort_as_half(__ldg(table + gate[n - 1])));
}

extern "C" int lingbot_v100_moe_activation_lut(
    void* projected, const void* gate, const void* table, int64_t n, cudaStream_t stream) {
    if (n <= 0) return cudaErrorInvalidValue;
    const int64_t wanted = (n / 2 + 255) / 256;
    const int blocks = int(wanted > 1024 ? 1024 : (wanted > 0 ? wanted : 1));
    swiglu_lut<<<blocks, 256, 0, stream>>>(
        static_cast<__half*>(projected), static_cast<const unsigned short*>(gate),
        static_cast<const unsigned short*>(table), n);
    return cudaGetLastError();
}
