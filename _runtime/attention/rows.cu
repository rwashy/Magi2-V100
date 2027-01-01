// FP16 input and FP32 statistics. Match PyTorch's four-lane per-thread sum,
// then reduce the y dimension of the block before an ascending warp tree.
typedef unsigned short H;
__device__ __forceinline__ H pack(float x){H b;asm("cvt.rn.f16.f32 %0, %1;":"=h"(b):"f"(x));return b;}
__device__ __forceinline__ float val(H a){float b;asm("cvt.f32.f16 %0, %1;":"=f"(b):"h"(a));return b;}
template<int C,int B> __device__ void rms(const ushort4* src,float4* fp,ushort4* fp16,const float4 *w,int n) {
    int tid=threadIdx.x;
    unsigned row=blockIdx.x;
    if(row>=n)return;
    constexpr int R=C/(B*4);
    ushort4 buf[R]; float ax=0,ay=0,az=0,aw=0;
    #pragma unroll
    for(int k=0;k<R;k++){
        ushort4 a=src[row*(C/4)+tid+k*B];buf[k]=a;
        ax+=val(a.x)*val(a.x);ay+=val(a.y)*val(a.y);az+=val(a.z)*val(a.z);aw+=val(a.w)*val(a.w);
    }
    float v=((ax+ay)+az)+aw;
    __shared__ float yp[B];
    yp[tid]=v;
    #pragma unroll
    for(int k=B/2;k>=32;k/=2){
        __syncthreads();
        if(tid<k){v+=yp[tid+k];yp[tid]=v;}
    }
    if(tid<32){
        #pragma unroll
        for(int k=1;k<32;k*=2)v+=__shfl_down_sync(0xffffffffu,v,k);
        if(!tid)yp[0]=rsqrtf(v*(1.f/C)+1.e-6f);
    }
    __syncthreads();
    float gain=yp[0];
    #pragma unroll
    for(int k=0;k<R;k++){
        ushort4 z=buf[k]; int j=tid+k*B; unsigned pos=row*(C/4)+j;
        float4 y=make_float4(val(z.x)*gain,val(z.y)*gain,val(z.z)*gain,val(z.w)*gain);
        if(C==24576)fp[pos]=y;
        else {
            float4 f=w[j];
            fp16[pos]=make_ushort4(pack(y.x*f.x),pack(y.y*f.y),pack(y.z*f.z),pack(y.w*f.w));
        }
    }
}
extern "C" __global__ void wide_norm(const ushort4* src,float4* dst,int n){rms<24576,512>(src,dst,nullptr,nullptr,n);}
extern "C" __global__ void small_norm(const ushort4* src,ushort4* dst,const float4* w,int n){rms<6144,32>(src,nullptr,dst,w,n);}
__device__ __forceinline__ float combine(float a,float b,float c,float d,int m) {
    if(m==1)return (a+b)+(c+d);
    if(m==2)return (a+c)+(b+d);
    return ((a+b)+c)+d;
}
extern "C" __global__ void sink(const float4* src,ushort4* dst,int n,int mode){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    float v[4][4];
    #pragma unroll
    for(int a=0;a<4;a++){
        float4 z=src[i*4+a];v[a][0]=z.x;v[a][1]=z.y;v[a][2]=z.z;v[a][3]=z.w;
    }
    #pragma unroll 1
    for(int j=0;j<20;j++){
        #pragma unroll
        for(int b=0;b<4;b++){
            float d=combine(v[0][b],v[1][b],v[2][b],v[3][b],mode/3)+1.e-12f;
            #pragma unroll
            for(int a=0;a<4;a++)v[a][b]=__fdiv_rn(v[a][b],d);
        }
        #pragma unroll
        for(int a=0;a<4;a++){
            float d=combine(v[a][0],v[a][1],v[a][2],v[a][3],mode%3)+1.e-12f;
            #pragma unroll
            for(int b=0;b<4;b++)v[a][b]=__fdiv_rn(v[a][b],d);
        }
    }
    #pragma unroll
    for(int a=0;a<4;a++)dst[i*4+a]=make_ushort4(pack(v[a][0]),pack(v[a][1]),pack(v[a][2]),pack(v[a][3]));
}
