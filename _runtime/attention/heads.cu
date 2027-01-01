// 4096 half values per row at an 8192-half stride.
// One warp per 128 FP16 bit patterns. Exact power-of-two normalization in exponent space.
// Header = raw flag | peak exponent | byte offset / 4. Store sign and mantissa literally.
extern "C" __global__ void emit_heads(const H* x0,U* data,int n){
    U g=(blockIdx.x*blockDim.x+threadIdx.x)>>5,l=threadIdx.x&31;
    if(g>=n)return;
    const H* src=x0+(g/32)*8192+(g%32)*128;
    U a[4],hi=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        a[j]=src[32*j+l];
        hi=max(hi,(a[j]>>10)&31);
    }
    #pragma unroll
    for(int i=16;i;i>>=1)hi=max(hi,__shfl_xor_sync(ALL,hi,i));
    U count=0,slot[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        U mask=__ballot_sync(ALL,hi-((a[j]>>10)&31)>=7);
        slot[j]=count+__popc(mask&((1u<<l)-1));
        count+=__popc(mask);
    }
    bool raw=count>24;
    U words=raw?64:56+(count+3)/4, off=0;
    if(!l){
        off=atomicAdd(data,words);
        data[1+g]=off|(hi<<26)|(raw?0x80000000u:0);
    }
    off=__shfl_sync(ALL,off,0);
    U* dst=data+1+n+off;
    if(raw){
        #pragma unroll
        for(int j=0;j<4;j++)reinterpret_cast<H*>(dst)[32*j+l]=a[j];
        return;
    }
    // Padding bytes never contain stale device data.
    if(l<((4-count%4)%4))reinterpret_cast<unsigned char*>(dst+56)[count+l]=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        U x=a[j], e=(x>>10)&31, gap=hi-e;
        if(gap>=7)reinterpret_cast<unsigned char*>(dst+56)[slot[j]]=e;
        U val=(x&1023)|((x>>15)<<10)|(min(gap,7u)<<11);
        U i=(l*32)/14,s=l*32%14;
        U w=__shfl_sync(ALL,val,i&31)>>s;
        w|=__shfl_sync(ALL,val,(i+1)&31)<<(14-s);
        w|=__shfl_sync(ALL,val,(i+2)&31)<<(28-s);
        U tail=__shfl_sync(ALL,val,(i+3)&31);
        if(s>10)w|=tail<<((42-s)&31);
        if(l<14)dst[14*j+l]=w;
    }
}
extern "C" __global__ void take_heads(const U* data,H* x0,int n){
    U g=(blockIdx.x*blockDim.x+threadIdx.x)>>5,l=threadIdx.x&31;
    if(g>=n)return;
    H* dst=x0+(g/32)*8192+(g%32)*128;
    U tag=data[1+g],hi=(tag>>26)&31;
    const U* src=data+1+n+(tag&0x03ffffffu);
    if(tag>>31){
        #pragma unroll
        for(int j=0;j<4;j++)dst[32*j+l]=reinterpret_cast<const H*>(src)[32*j+l];
        return;
    }
    U count=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        U w=l<14?src[j*14+l]:0;
        U s=(l*14)&31,i=l*14/32;
        U val=__shfl_sync(ALL,w,i)>>s;
        U other=__shfl_sync(ALL,w,i+1);
        if(s>18)val|=other<<((32-s)&31);
        U gap=(val>>11)&7;
        U mask=__ballot_sync(ALL,gap==7);
        U slot=count+__popc(mask&((1u<<l)-1));
        U e=(gap==7)?reinterpret_cast<const unsigned char*>(src+56)[slot]:hi-gap;
        dst[32*j+l]=(val&1023)|((val&1024)<<5)|(e<<10);
        count+=__popc(mask);
    }
}

// Leave the length at z[0] available for the host. Move its on-wire copy to
// the end, or emit only the original 64 words per group if compression lost.
// This makes the first 57*n words at z+1 safe to send before the CPU reads length.
extern "C" __global__ void seal_heads(const H* src, U* z, int n){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    U words=z[0], used=1u+n+words;
    if(used<64u*n){
        if(!i)z[used]=words;
        return;
    }
    const U* in=reinterpret_cast<const U*>(src);
    for(;i<64u*n;i+=gridDim.x*blockDim.x)
        z[1+i]=in[(i/2048)*4096+i%2048];
}
