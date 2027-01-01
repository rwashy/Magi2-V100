// Probe only. One 16x128 output tile, 8 warps. No global FP16 weight tensor.
#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda;
extern "C" __global__ void direct(const half* X,const unsigned char* Q,
                     const float* scale,half* Y,int K,int N){
  const int t=threadIdx.x, warp=t/32, n0=(blockIdx.x%(N/128))*128;
  const int m0=(blockIdx.x/(N/128))*16;
  __shared__ __align__(32) half B[128*16];
  __shared__ __align__(32) float C[16*128];
  wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
  wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b;
  wmma::fragment<wmma::accumulator,16,16,16,float> c;
  wmma::fill_fragment(c,0.f);
  for(int k=0;k<K;k+=16){
    #pragma unroll
    for(int u=t;u<1024;u+=256){
      int n=n0+u/8;
      int v=Q[n*(K/2)+k/2+u%8];
      float s=scale[n];
      B[u*2]=__float2half_rn((float)(((v&15)^8)-8)*s);
      B[u*2+1]=__float2half_rn((float)(((v>>4)^8)-8)*s);
    }
    __syncthreads();
    wmma::load_matrix_sync(a,X+m0*K+k,K);
    wmma::load_matrix_sync(b,B+warp*256,16);
    wmma::mma_sync(c,a,b,c);
    __syncthreads();
  }
  wmma::store_matrix_sync(C+16*warp,c,128,wmma::mem_row_major);
  __syncthreads();
  for(int u=t;u<16*128;u+=256) Y[(m0+u/128)*N+n0+u%128]=__float2half_rn(C[u]);
}
