// SM70 INT8 storage, FP16 TensorOp GEMM, FP32 accumulator and postscale.
// Bounded mode expands only the currently used expert projection.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdint.h>

template<int Group>
__global__ void expand8(const int2* q, const __half* scales, __half2* dst, int64_t groups8) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < groups8; i += int64_t(gridDim.x) * blockDim.x) {
        const int2 word = q[i];
        const int8_t* v = reinterpret_cast<const int8_t*>(&word);
        float s = 1.f;
        if (Group) s = __half2float(scales[i / (Group ? Group / 8 : 1)]);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            dst[4*i+j] = __floats2half2_rn(float(v[2*j])*s, float(v[2*j+1])*s);
    }
}

extern "C" int lingbot_post_expand(const void* q, const void* scales, void* dst,
                                   int64_t n, int group, cudaStream_t stream) {
    if (n <= 0 || n % 8 || (group != 0 && group != 32 && group != 64) ||
        (group && (n % group || !scales))) return cudaErrorInvalidValue;
    int64_t groups8 = n / 8;
    const int blocks = int((groups8 + 255)/256 > 4096 ? 4096 : (groups8 + 255)/256);
    const auto* src = static_cast<const int2*>(q);
    const auto* s = static_cast<const __half*>(scales);
    auto* out = static_cast<__half2*>(dst);
    if (group == 0) expand8<0><<<blocks,256,0,stream>>>(src,s,out,groups8);
    if (group == 32) expand8<32><<<blocks,256,0,stream>>>(src,s,out,groups8);
    if (group == 64) expand8<64><<<blocks,256,0,stream>>>(src,s,out,groups8);
    return cudaGetLastError();
}

extern "C" int lingbot_post_gemm(cublasHandle_t handle, const void* x, const void* w,
                                 void* accum, int m, int n, int k) {
    // PyTorch owns this stream-local handle. Do not alter its math/pointer
    // modes. Explicitly request FP32 output and a TensorOp algorithm.
    cublasPointerMode_t mode;
    auto status = cublasGetPointerMode(handle, &mode);
    if (status != CUBLAS_STATUS_SUCCESS) return int(status);
    if (mode != CUBLAS_POINTER_MODE_HOST) return -1;
    const float alpha = 1.f, beta = 0.f;
    status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha,
        w, CUDA_R_16F, k, x, CUDA_R_16F, k, &beta, accum, CUDA_R_32F, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (status == CUBLAS_STATUS_SUCCESS) return 0;
    if (status != CUBLAS_STATUS_NOT_SUPPORTED && status != CUBLAS_STATUS_INVALID_VALUE &&
        status != CUBLAS_STATUS_ARCH_MISMATCH) return int(status);
    status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha,
        w, CUDA_R_16F, k, x, CUDA_R_16F, k, &beta, accum, CUDA_R_32F, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return status == CUBLAS_STATUS_SUCCESS ? -2 : int(status);
}

__global__ void epilogue(const float* accum, const float* scale, __half* out, int64_t count, int n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(gridDim.x) * blockDim.x)
        out[i] = __float2half_rn(accum[i] * scale[i % n]);
}

extern "C" int lingbot_post_epilogue(const void* acc, const void* scale, void* out,
                                     int64_t count, int n, cudaStream_t stream) {
    const int blocks = int((count+255)/256 > 4096 ? 4096 : (count+255)/256);
    epilogue<<<blocks,256,0,stream>>>(static_cast<const float*>(acc),
        static_cast<const float*>(scale), static_cast<__half*>(out), count, n);
    return cudaGetLastError();
}
