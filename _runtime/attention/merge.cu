// One 128-thread row. Read eight FP16 contributors, preserve FP32 rounding and cast once.
typedef unsigned short H;
__device__ __forceinline__ H pack(float x){ H b; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(b):"f"(x)); return b; }
__device__ __forceinline__ float val(H x){float b; asm("cvt.f32.f16 %0, %1;" : "=f"(b):"h"(x));return b;}
__device__ __forceinline__ float reduce8(float *x,int mode) {
    float a=x[0],b=x[1],c=x[2],d=x[3],e=x[4],f=x[5],g=x[6],h=x[7];
    if(mode==0)return (a+e)+(b+f)+(c+g)+(d+h);
    if(mode==1)return (a+c+e+g)+(b+d+f+h);
    if(mode==2)return a+b+c+d+e+f+g+h;
    if(mode==3)return ((a+e)+(c+g))+((b+f)+(d+h));
    if(mode==4)return ((a+b)+(c+d))+((e+f)+(g+h));
    if(mode==5)return ((a+e)+(b+f))+((c+g)+(d+h));
    return (a+c)+(b+d)+(e+g)+(f+h);
}
extern "C" __global__ void blend(const ushort4 *__restrict__ src, const float *__restrict__ prob, ushort4 *__restrict__ dst,int n,int stride,int mode) {
    int tid=blockIdx.x*256+threadIdx.x, t=tid>>7, i=tid&127;
    if(t>=n)return;
    float x[4][8];
    #pragma unroll
    for(int j=0;j<8;j++) {
        ushort4 z=src[(8*t+j)*128+i];
        float w=prob[8*t+j];
        x[0][j]=__fmul_rn(val(z.x),w);
        x[1][j]=__fmul_rn(val(z.y),w);
        x[2][j]=__fmul_rn(val(z.z),w);
        x[3][j]=__fmul_rn(val(z.w),w);
    }
    dst[t*stride+i]=make_ushort4(pack(reduce8(x[0],mode)),pack(reduce8(x[1],mode)),pack(reduce8(x[2],mode)),pack(reduce8(x[3],mode)));
}
