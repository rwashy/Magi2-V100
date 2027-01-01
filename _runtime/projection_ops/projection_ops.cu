// SM70 FP32 norm statistics and rotary factors, FP16 activations.
// Consume the original strided split projections, without packing the Q and K tensors first.
typedef unsigned short H;
__device__ __forceinline__ H pack(float x) { H b; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(b):"f"(x)); return b; }
__device__ __forceinline__ float val(H x) { float b; asm("cvt.f32.f16 %0, %1;" : "=f"(b):"h"(x)); return b; }
__device__ __forceinline__ float mul(float a,float b){return __fmul_rn(a,b);}
__device__ __forceinline__ float add(float a,float b){return __fadd_rn(a,b);}
__device__ __forceinline__ float sum4(float a,float b,float c,float d,int k){
  if(k==1)return add(add(a,b),add(c,d));
  if(k==2)return add(add(a,c),add(b,d));
  if(k==3)return add(add(add(a,c),b),d);
  if(k==4)return add(add(add(a,d),b),c);
  return add(add(add(a,b),c),d);
}
// Same two explicit FP32 products per rotary component. No contraction into FMA.
extern "C" __global__ void qkv(const H* raw,const float* qw,const float* kw,const float* rope,
                               H* q,H* k,H* v,int rows,int mode,float* debug,int rw) {
    unsigned head=(blockIdx.x*256u+threadIdx.x)>>5;
    int lane=threadIdx.x&31, h=head%80, t=head/80;
    if(t>=rows)return;
    const H* src=raw+head*128;
    if(h>=72){
        ((unsigned long long*)(v+(t*8+h-72)*128))[lane]=((const unsigned long long*)src)[lane];
        return;
    }
    H* dst=h<64?q+(t*64+h)*128:k+(t*8+h-64)*128;
    const float *w=h<64?qw:kw;
    const float *r=rope+t*rw;
    int split=rw/2;
    int base=((mode/5)%2)?lane*4:lane;
    int stride=((mode/5)%2)?1:32;
    float a=val(src[base]),b=val(src[base+stride]),c=val(src[base+2*stride]),d=val(src[base+3*stride]);
    float sum=sum4(mul(a,a),mul(b,b),mul(c,c),mul(d,d),mode%5);
    // Match this PyTorch build's block_x_reduce warp order exactly.
    for(int i=1;i<32;i<<=1)sum=add(sum,__shfl_down_sync(0xffffffffu,sum,i));
    float mean=__shfl_sync(0xffffffffu,sum,0)*0.0078125f;
    if(mode>=10){
       if(lane==0)debug[t*72+h]=mean;
       return;
    }
    float inv=rsqrtf(mean+1.e-6f);
    for(int j=lane;j<split;j+=32){
       float l=mul(mul(val(src[j]),inv),w[j]);
       float u=mul(mul(val(src[j+split]),inv),w[j+split]);
       dst[j]=pack(add(mul(l,r[j+split]),-mul(u,r[j])));
       dst[j+split]=pack(add(mul(u,r[j+split]),mul(l,r[j])));
    }
    for(int j=rw+lane;j<128;j+=32)dst[j]=pack(mul(mul(val(src[j]),inv),w[j]));
}
extern "C" __global__ void gated(const H* x,const float* gates,H* dest){
    unsigned j=blockIdx.x*256u+threadIdx.x;
    dest[j]=pack(mul(val(x[j]),gates[j/128]));
}
// Reuse the FP32 square buffer for the mandatory FP32 mHC linear input.
// Keep the original contiguous mean kernel and the 256-row cuBLAS reduction order.
extern "C" __global__ void square(const H* x,float* dest){
    unsigned j=blockIdx.x*256u+threadIdx.x;
    float v=val(x[j]);dest[j]=mul(v,v);
}
extern "C" __global__ void normalized(const H* x,const float* gain,float* dest){
    unsigned j=blockIdx.x*256u+threadIdx.x;
    dest[j]=mul(val(x[j]),gain[j/24576]);
}
extern "C" __global__ void prenorm(const H* x,const float* gain,const float* w,H* dest){
    unsigned j=blockIdx.x*256u+threadIdx.x;
    dest[j]=pack(mul(mul(val(x[j]),gain[j/6144]),w[j%6144]));
}
