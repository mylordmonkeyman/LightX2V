// SM70 W8A16, row-major X[M,K], signed Q[N,K], FP32 row scales.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>

namespace wmma = nvcuda::wmma;

// Four warps, each owns a separate 32x32 output quadrant (four WMMA
// fragments). A short-M specialization instead assigns 16x32 per warp.
// No global expanded weights or FP32 output buffer.
template<int BM>
__global__ void fused_w8a16(const __half* x, const int8_t* q,
                            const float* scale, __half* out,
                            int m, int n, int k) {
    constexpr int BN = 64, BK = 32, LD = 40, WM = BM / 2;
    // Reuse the operand scratch for the output epilogue after the final
    // CTA barrier. This reduces shared footprint to 8 or 16 KiB per CTA.
    constexpr int operand_bytes = (BM+BN)*LD*sizeof(__half);
    constexpr int output_bytes = BM*BN*sizeof(float);
    constexpr int scratch_bytes = operand_bytes > output_bytes ? operand_bytes : output_bytes;
    __shared__ __align__(32) unsigned char scratch[scratch_bytes];
    auto* a = reinterpret_cast<__half (*)[LD]>(scratch);
    auto* b = reinterpret_cast<__half (*)[LD]>(scratch + BM*LD*sizeof(__half));
    auto* c = reinterpret_cast<float (*)[BN]>(scratch);
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int wr = (warp / 2) * WM, wc = (warp % 2) * 32;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc[WM/16][2];
    #pragma unroll
    for (int i=0; i<WM/16; ++i)
        #pragma unroll
        for (int j=0; j<2; ++j) wmma::fill_fragment(acc[i][j], 0.f);

    for (int base=0; base<k; base+=BK) {
        // Vector loads along K. Weights are stored by output row, so the
        // shared B tile is already the column-major layout of Q^T.
        for (int v=tid; v<BM*(BK/8); v+=blockDim.x) {
            int r=v/(BK/8), kk=(v%(BK/8))*8;
            int4 word = make_int4(0,0,0,0);
            if (row0+r<m)
                word=*reinterpret_cast<const int4*>(x+int64_t(row0+r)*k+base+kk);
            *reinterpret_cast<int4*>(&a[r][kk])=word;
        }
        for (int v=tid; v<BN*(BK/8); v+=blockDim.x) {
            int r=v/(BK/8), kk=(v%(BK/8))*8;
            int2 word = make_int2(0,0);
            if (col0+r<n)
                word=*reinterpret_cast<const int2*>(q+int64_t(col0+r)*k+base+kk);
            const int8_t* bytes=reinterpret_cast<const int8_t*>(&word);
            auto* dst=reinterpret_cast<__half2*>(&b[r][kk]);
            #pragma unroll
            for (int i=0; i<4; ++i)
                dst[i]=__floats2half2_rn(float(bytes[2*i]),float(bytes[2*i+1]));
        }
        __syncthreads();
        #pragma unroll
        for (int kk=0; kk<BK; kk+=16) {
            wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> af[WM/16];
            wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> bf[2];
            #pragma unroll
            for (int i=0; i<WM/16; ++i)
                wmma::load_matrix_sync(af[i], &a[wr+i*16][kk], LD);
            #pragma unroll
            for (int j=0; j<2; ++j)
                wmma::load_matrix_sync(bf[j], &b[wc+j*16][kk], LD);
            #pragma unroll
            for (int i=0; i<WM/16; ++i)
                #pragma unroll
                for (int j=0; j<2; ++j)
                    wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }
    // WMMA fragment lane layout is architecture-specific. Materialize only
    // the CTA-local tile in shared memory, then scale in FP32 and cast once.
    #pragma unroll
    for (int i=0; i<WM/16; ++i)
        #pragma unroll
        for (int j=0; j<2; ++j)
            wmma::store_matrix_sync(&c[wr+i*16][wc+j*16], acc[i][j], BN, wmma::mem_row_major);
    __syncthreads();
    for (int v=tid; v<BM*BN; v+=blockDim.x) {
        int r=v/BN, col=v%BN;
        if (row0+r<m && col0+col<n)
            out[int64_t(row0+r)*n+col0+col]=__float2half_rn(c[r][col]*scale[col0+col]);
    }
}

extern "C" int lingbot_fused_w8a16(const void* x, const void* q,
                                   const void* scale, void* out,
                                   int m, int n, int k, cudaStream_t stream) {
    if (!x || !q || !scale || !out || m<=0 || n<=0 || k<=0 || k%32 ||
        (reinterpret_cast<uintptr_t>(x)%16) || (reinterpret_cast<uintptr_t>(q)%8))
        return cudaErrorInvalidValue;
    auto a=static_cast<const __half*>(x);
    auto b=static_cast<const int8_t*>(q);
    auto s=static_cast<const float*>(scale);
    auto c=static_cast<__half*>(out);
    if (m<=32)
        fused_w8a16<32><<<dim3((n+63)/64,(m+31)/32),128,0,stream>>>(a,b,s,c,m,n,k);
    else
        fused_w8a16<64><<<dim3((n+63)/64,(m+63)/64),128,0,stream>>>(a,b,s,c,m,n,k);
    return cudaGetLastError();
}
