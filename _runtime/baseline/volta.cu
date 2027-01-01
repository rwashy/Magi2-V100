// SM70, header-free NVRTC. Packed low then high int4. One kernel scales and stores fp16.
typedef unsigned short H;
__device__ H fp16(float a) { H b; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(b):"f"(a)); return b; }
__device__ float fp32(H a) { float b; asm("cvt.f32.f16 %0, %1;" : "=f"(b):"h"(a));return b; }
extern "C" __global__ void expand4(const unsigned char* p,const float* s,H* y,int cols,int rows,int rowstride,int qstride,int sstride){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=cols*rows)return;
 int row=i/cols, bank=row/rowstride;
 unsigned char b=p[bank*qstride+(row%rowstride)*cols+i%cols];
 float scale=s[bank*sstride+row%rowstride];
 int lo=int(b&15),hi=int(b>>4);
 y[2*i]=fp16((lo>=8?lo-16:lo)*scale);
 y[2*i+1]=fp16((hi>=8?hi-16:hi)*scale);
}
// 256-wide orthogonal transform. One H4 per base-four digit, no cross-token mixing.
extern "C" __global__ void actrot(const H* x,H* out,int width,int pair){
 __shared__ float tmp[256];
 int lane=threadIdx.x, i=blockIdx.x*256+lane;
 int j=i+(pair? (i/width)*width:0);
 float v=fp32(x[j]);
 if(pair){
   float u=fp32(x[j+width]);
   v=fminf(v,7.f);
   v=fp32(fp16(v*(1.f/(1.f+expf(-1.702f*v)))*(fminf(7.f,fmaxf(-7.f,u))+1.f)));
 }
 #pragma unroll
 for(int stride=1;stride<=64;stride*=4){
   tmp[lane]=v;__syncthreads();
   int start=lane&~(3*stride);
   float total=(tmp[start]+tmp[start+stride])+(tmp[start+2*stride]+tmp[start+3*stride]);
   v=total-2.f*tmp[lane^(3*stride)];
   __syncthreads();
 }
 out[i]=fp16(v*(1.f/16.f));
}
