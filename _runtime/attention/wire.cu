// One warp per group of 128 FP16 values. Lossless frame metadata: 24-bit
// offset in uint32 words | 5-bit minimum exponent | 3-bit delta width.
// Floating point values are never interpreted on the exact path.
typedef unsigned short H;
typedef unsigned int U;
__device__ __forceinline__ H fp16(float x){H b;asm("cvt.rn.f16.f32 %0, %1;":"=h"(b):"f"(x));return b;}
__device__ __forceinline__ float fp32(H a){float b;asm("cvt.f32.f16 %0, %1;":"=f"(b):"h"(a));return b;}
#define ALL 0xffffffffu
extern "C" __global__ void compact(const H* x,U* wire,int n){
    U tid=blockIdx.x*blockDim.x+threadIdx.x, g=tid>>5, l=tid&31;
    if(g>=n)return;
    U h[4];U lo=31,hi=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        h[j]=x[g*128+j*32+l];
        U e=h[j]>>10&31;
        lo=min(lo,e);hi=max(hi,e);
    }
    #pragma unroll
    for(int k=16;k;k>>=1){
        lo=min(lo,__shfl_xor_sync(ALL,lo,k));
        hi=max(hi,__shfl_xor_sync(ALL,hi,k));
    }
    int b=32-__clz(hi-lo),w=b+11;
    U offset=0;
    if(l==0){
        offset=atomicAdd(wire,w*4);
        wire[1+g]=(offset<<8)|(lo<<3)|b;
    }
    offset=__shfl_sync(ALL,offset,0);
    U* dst=wire+1+n+offset;
    // Each word can overlap at most four consecutive deltas.
    int a=(l*32)/w, shift=(l*32)%w;
    #pragma unroll
    for(int j=0;j<4;j++){
        U v=h[j], code=(v&1023)|((v>>15)<<10)|((((v>>10)&31)-lo)<<11);
        U word=__shfl_sync(ALL,code,a&31)>>shift;
        #pragma unroll
        for(int k=1;k<4;k++){
            U add=__shfl_sync(ALL,code,(a+k)&31);
            int r=k*w-shift;
            if(r<32)word|=add<<r;
        }
        if(l<w)dst[j*w+l]=word;
    }
}
extern "C" __global__ void restore(const U* wire,H* y,int n){
    U tid=blockIdx.x*blockDim.x+threadIdx.x, g=tid>>5, l=tid&31;
    if(g>=n)return;
    U info=wire[1+g],lo=(info>>3)&31,w=11+(info&7);
    const U* src=wire+1+n+(info>>8);
    U pos=l*w, shift=pos&31;
    #pragma unroll
    for(int j=0;j<4;j++){
        U v=l<w?src[j*w+l]:0;
        U tmp=__shfl_sync(ALL,v,pos>>5)>>shift;
        U next=__shfl_sync(ALL,v,(pos>>5)+1);
        if(shift+w>32)tmp|=next<<(32-shift);
        U code=tmp&((1u<<w)-1);
        y[g*128+j*32+l]=(code&1023)|((code&1024)<<5)|(((code>>11)+lo)<<10);
    }
}
extern "C" __global__ void q8(const H* x,U* wire,int n,int width,int stride){
    U tid=blockIdx.x*blockDim.x+threadIdx.x, g=tid>>5, l=tid&31;
    if(g>=n)return;
    float h[4];float scale=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        h[j]=fp32(x[((g/width)*stride+g%width)*128+j*32+l]);
        scale=fmaxf(scale,fabsf(h[j]));
    }
    #pragma unroll
    for(int k=16;k;k>>=1)scale=fmaxf(scale,__shfl_xor_sync(ALL,scale,k));
    scale*=1.f/127.f;
    if(!l)wire[g]=__float_as_uint(scale);
    float inv=scale==0?0:1.f/scale;
    U packed=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int a=__float2int_rn(h[j]*inv);
        packed|=(U(a)&255)<<(8*j);
    }
    wire[n+tid]=packed;
}
extern "C" __global__ void dq8(const U* wire,H* y,int n,int width,int stride){
    U tid=blockIdx.x*blockDim.x+threadIdx.x, g=tid>>5, l=tid&31;
    if(g>=n)return;
    float scale=__uint_as_float(wire[g]);
    U packed=wire[n+tid];
    #pragma unroll
    for(int j=0;j<4;j++){
        int a=int(packed<<(24-8*j))>>24;
        y[((g/width)*stride+g%width)*128+j*32+l]=fp16(a*scale);
    }
}

// 128 signed values in 16 words and one FP32 scale. Two codes per byte.
extern "C" __global__ void q4(const H* x,U* wire,int n,int width,int stride){
    U tid=blockIdx.x*blockDim.x+threadIdx.x, g=tid>>5, l=tid&31;
    if(g>=n)return;
    float h[4];float scale=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        h[j]=fp32(x[((g/width)*stride+g%width)*128+j*32+l]);
        scale=fmaxf(scale,fabsf(h[j]));
    }
    #pragma unroll
    for(int k=16;k;k>>=1)scale=fmaxf(scale,__shfl_xor_sync(ALL,scale,k));
    scale*=1.f/7.f;
    if(!l)wire[g]=__float_as_uint(scale);
    float inv=scale==0?0:1.f/scale;
    U packed=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int a=__float2int_rn(h[j]*inv);
        packed|=(U(a)&15)<<(4*j);
    }
    U other=__shfl_xor_sync(ALL,packed,16);
    if(l<16)wire[n+g*16+l]=packed|(other<<16);
}
extern "C" __global__ void dq4(const U* wire,H* y,int n,int width,int stride){
    U tid=blockIdx.x*blockDim.x+threadIdx.x, g=tid>>5, l=tid&31;
    if(g>=n)return;
    float scale=__uint_as_float(wire[g]);
    U packed=wire[n+g*16+(l&15)]>>((l>>4)*16);
    #pragma unroll
    for(int j=0;j<4;j++){
        int a=int(packed<<(28-4*j))>>28;
        y[((g/width)*stride+g%width)*128+j*32+l]=fp16(a*scale);
    }
}
