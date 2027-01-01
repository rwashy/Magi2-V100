// SM70 only. Concatenated with the original merge.cu at compile time, --fmad=false.
__device__ __forceinline__ float sigmoid_exact(float a){
    return 1.f/(1.f+expf(-a));
}
extern "C" __global__ void rank_score(const float *src,const float *bias,float *dest,int n){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<n)dest[j]=sigmoid_exact(src[j])+bias[j%256];
}
extern "C" __global__ void vote(const float *src,const long long *ids,float *prob,int *tally,int *mandatory,int n,int vid,int mode){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n)return;
    int id[8]; float a[8];
    #pragma unroll
    for(int j=0;j<8;j++){
        id[j]=int(ids[8*t+j]);a[j]=sigmoid_exact(src[256*t+id[j]]);
    }
    float s=0.f;
    if(mode==0){
        #pragma unroll
        for(int j=0;j<8;j++)s+=a[j];
    }else if(mode==1){
        s=((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));
    }else if(mode==2){
        s=((a[0]+a[2])+(a[1]+a[3]))+((a[4]+a[6])+(a[5]+a[7]));
    }else if(mode==3){
        s=((a[0]+a[4])+(a[1]+a[5]))+((a[2]+a[6])+(a[3]+a[7]));
    }else{
        s=reduce8(a,mode-4);
    }
    s=fmaxf(s,1.e-12f);
    #pragma unroll
    for(int j=0;j<8;j++){
        float w=__fdiv_rn(a[j],s)*5.16f;
        prob[8*t+j]=w;
        if(t<vid)atomicAdd(tally+id[j],__float2int_rn(w*2048.f));
        else atomicExch(mandatory+id[j],1);
    }
}
// round-to-nearest FP16 at the original materialization points
__device__ __forceinline__ H hsum(H a,H b) {
    return pack(__fadd_rn(val(a),val(b)));
}
extern "C" __global__ void shared_act(const H* pair,const H* delta,H* out,int n,int width,int use_delta) {
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    if (x>=n) return;
    int i=x+(x/width)*width,j=i+width;
    H a=pair[i],b=pair[j];
    if(use_delta){a=hsum(a,delta[i]);b=hsum(b,delta[j]);}
    float g=fminf(7.f,val(a)),u=fminf(7.f,fmaxf(-7.f,val(b)));
    float w=1.f/(1.f+expf(-1.702f*g));
    out[x]=pack((g*w)*(u+1.f));
}
// Down LoRA correction then modality sum, retaining two successive half roundings
extern "C" __global__ void add_two(ushort4* x,const ushort4* a,const ushort4* b,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    ushort4 l=x[i],m=a[i],r=b[i];
    x[i]=make_ushort4(hsum(hsum(l.x,m.x),r.x),hsum(hsum(l.y,m.y),r.y),
                     hsum(hsum(l.z,m.z),r.z),hsum(hsum(l.w,m.w),r.w));
}
// The 8 slots are sorted using the unmodified PyTorch stable sort.
// Trimmed entries have expert id 256 and sort to the end.
extern "C" __global__ void inverse_order(const long long* perm,int* inv,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)inv[perm[i]]=i;
}
// For masked direct output use the original 8-slot layout; for compact use
// the valid prefix in expert-major order, followed by an implicit zero suffix.
extern "C" __global__ void blend_valid(const ushort4* src,const float* p,const int* inv,
                                       ushort4* dst,int n,int stride,int used,int compact){
    int tid=blockIdx.x*256+threadIdx.x,t=tid>>7,i=tid&127;
    if(t>=n)return;
    float x[4][8];
    #pragma unroll
    for (int j=0;j<8;j++){
        int pos=t*8+j,slot=inv[pos];
        ushort4 z=make_ushort4(0,0,0,0);
        if(slot<used)z=src[(compact?slot:pos)*128+i];
        float w=p[pos];
        x[0][j]=__fmul_rn(val(z.x),w);
        x[1][j]=__fmul_rn(val(z.y),w);
        x[2][j]=__fmul_rn(val(z.z),w);
        x[3][j]=__fmul_rn(val(z.w),w);
    }
    dst[t*stride+i]=make_ushort4(pack(reduce8(x[0],0)),pack(reduce8(x[1],0)),pack(reduce8(x[2],0)),pack(reduce8(x[3],0)));
}
// Original 96-coordinate RoPE, head width 128. Upper and lower halves
// each use the corrected FP16 input before their original norm products.
extern "C" __global__ void qkv_lora(const H* raw,const H* delta,const float* qw,const float* kw,
                             const float* rope,H* q,H* k,H* v,int rows){
    int head=(blockIdx.x*256+threadIdx.x)>>5;
    int lane=threadIdx.x&31,h=head%80,t=head/80;
    if(t>=rows)return;
    const H* src=raw+head*128;
    const H* d=delta+head*128;
    if(h>=72){
        ushort4 a=((const ushort4*)src)[lane],b=((const ushort4*)d)[lane];
        ((ushort4*)(v+(t*8+h-72)*128))[lane]=make_ushort4(hsum(a.x,b.x),hsum(a.y,b.y),hsum(a.z,b.z),hsum(a.w,b.w));
        return;
    }
    H* dst=h<64?q+(t*64+h)*128:k+(t*8+h-64)*128;
    const float* w=h<64?qw:kw;
    const float* r=rope+t*96;
    float u[4];
    #pragma unroll
    for(int j=0;j<4;j++) u[j]=val(hsum(src[lane+32*j],d[lane+32*j]));
    float a=u[0],b=u[1],c=u[2],e=u[3];
    float ss=((a*a+b*b)+c*c)+e*e;
    #pragma unroll
    for(int j=1;j<32;j*=2)ss+=__shfl_down_sync(0xffffffffu,ss,j);
    float inv=rsqrtf(__shfl_sync(0xffffffffu,ss,0)*(1.f/128)+1.e-6f);
    // The adjacent 48-wide half is in lane XOR 16 of another 32-wide strip.
    float va=(a*inv)*w[lane],vb=(b*inv)*w[32+lane],vc=(c*inv)*w[64+lane];
    float p=__shfl_xor_sync(0xffffffffu,va,16);
    float s=__shfl_xor_sync(0xffffffffu,vb,16);
    float z=__shfl_xor_sync(0xffffffffu,vc,16);
    float lt=lane<16?s:z;
    dst[lane]=pack(va*r[lane+48]-lt*r[lane]);
    dst[32+lane]=lane<16?pack(vb*r[80+lane]-z*r[32+lane]):pack(vb*r[32+lane]+p*r[lane-16]);
    dst[64+lane]=pack(vc*r[64+lane]+(lane<16?p:s)*r[16+lane]);
    dst[96+lane]=pack((e*inv)*w[96+lane]);
}
