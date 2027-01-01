// SM70 W8A8 screening: per-row symmetric scales, real signed INT8 dot
// products with INT32 accumulation, then FP16 output for native SwiGLU.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdint.h>

__global__ void quant_rows(const __half* x, int8_t* q, float* scales, int k) {
    const int row = blockIdx.x;
    const __half* src = x + int64_t(row) * k;
    int8_t* dst = q + int64_t(row) * k;
    __shared__ float maxima[256];
    float mx = 0.f;
    for (int i = threadIdx.x; i < k; i += blockDim.x)
        mx = fmaxf(mx, fabsf(__half2float(src[i])));
    maxima[threadIdx.x] = mx;
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (threadIdx.x < d)
            maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + d]);
        __syncthreads();
    }
    const float scale = maxima[0] / 127.f;
    if (threadIdx.x == 0) scales[row] = scale;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        int v = scale > 0.f ? __float2int_rn(__half2float(src[i]) / scale) : 0;
        dst[i] = static_cast<int8_t>(max(-127, min(127, v)));
    }
}

// Portable Volta fallback, not a Tensor Core kernel. Each packed word
// contains four signed int8 operands; tile dimensions refer to int32 words.
__global__ void dp4a_mm(const int* a, const int* w, int* out, int m, int n, int k4) {
    constexpr int tile = 16;
    __shared__ int sa[tile][tile + 1], sw[tile][tile + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * tile + ty, col = blockIdx.x * tile + tx;
    int sum = 0;
    for (int base = 0; base < k4; base += tile) {
        const int wkrow = blockIdx.x * tile + ty;
        const int kk = base + tx;
        sa[ty][tx] = row < m && kk < k4 ? a[int64_t(row) * k4 + kk] : 0;
        sw[ty][tx] = wkrow < n && kk < k4 ? w[int64_t(wkrow) * k4 + kk] : 0;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < tile; ++j) sum = __dp4a(sa[ty][j], sw[tx][j], sum);
        __syncthreads();
    }
    if (row < m && col < n) out[int64_t(row) * n + col] = sum;
}

__global__ void rescale(const int* accum, const float* a, const float* w,
                        __half* out, int m, int n) {
    const int64_t size = int64_t(m) * n;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < size; i += int64_t(gridDim.x) * blockDim.x)
        out[i] = __float2half_rn(float(accum[i]) * a[i / n] * w[i % n]);
}

extern "C" int lingbot_w8a8_quant(const void* x, void* q, void* scale,
                                 int rows, int k, cudaStream_t stream) {
    if (rows <= 0 || k <= 0) return cudaErrorInvalidValue;
    quant_rows<<<rows, 256, 0, stream>>>(static_cast<const __half*>(x),
        static_cast<int8_t*>(q), static_cast<float*>(scale), k);
    return cudaGetLastError();
}

// PyTorch supplies the handle belonging to the current CUDA stream. The
// default cuBLAS INT8 algorithm is probed first; unsupported configurations
// use the explicitly signed SM70 DP4A fallback and report which path ran.
extern "C" int lingbot_w8a8_mm(cublasHandle_t handle, const void* a, const void* w,
                              void* accum, int m, int n, int k,
                              int force_dp4a, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0 || k % 4 || k > 131000) return -100;
    if (!force_dp4a) {
        const int alpha = 1, beta = 0;
        // Row-major A[M,K], W[N,K], C[M,N] are column-major
        // A^T[K,M], W^T[K,N], C^T[N,M] in cuBLAS.
        const cublasStatus_t status = cublasGemmEx(handle,
            CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha,
            w, CUDA_R_8I, k, a, CUDA_R_8I, k, &beta,
            accum, CUDA_R_32I, n, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        if (status == CUBLAS_STATUS_SUCCESS) return 0;
        if (status != CUBLAS_STATUS_NOT_SUPPORTED && status != CUBLAS_STATUS_ARCH_MISMATCH &&
            status != CUBLAS_STATUS_INVALID_VALUE) return -int(status);
    }
    dp4a_mm<<<dim3((n + 15) / 16, (m + 15) / 16), dim3(16,16), 0, stream>>>(
        static_cast<const int*>(a), static_cast<const int*>(w),
        static_cast<int*>(accum), m, n, k / 4);
    const auto err = cudaGetLastError();
    return err == cudaSuccess ? 1 : -1000 - int(err);
}

extern "C" int lingbot_w8a8_rescale(const void* accum, const void* a, const void* w,
                                   void* out, int m, int n, cudaStream_t stream) {
    const int64_t size = int64_t(m) * n;
    if (size <= 0) return cudaErrorInvalidValue;
    const int blocks = int((size + 255) / 256 > 4096 ? 4096 : (size + 255) / 256);
    rescale<<<blocks, 256, 0, stream>>>(static_cast<const int*>(accum),
        static_cast<const float*>(a), static_cast<const float*>(w),
        static_cast<__half*>(out), m, n);
    return cudaGetLastError();
}
