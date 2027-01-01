// One warp per contiguous group of 32. One exactly retained value, plus
// the exact binary16 magnitude of the second largest. Nibble 8 marks the winner.
extern "C" __global__ void qr(const H* x,U* wire,int n,int width,int stride){
    U tid=blockIdx.x*blockDim.x+threadIdx.x, g=tid>>5, l=tid&31;
    if(g>=4*n)return;
    U group=g>>2;
    U raw=x[((group/width)*stride+group%width)*128+(g&3)*32+l];
    U mag=raw&32767u, max1=mag;
    #pragma unroll
    for(int k=16;k;k>>=1)max1=max(max1,__shfl_xor_sync(ALL,max1,k));
    U winner=__ffs(__ballot_sync(ALL,mag==max1))-1;
    U outlier=__shfl_sync(ALL,raw,winner);
    U max2=winner==l?0:mag;
    #pragma unroll
    for(int k=16;k;k>>=1)max2=max(max2,__shfl_xor_sync(ALL,max2,k));
    if(l==0)wire[g]=(outlier<<16)|max2;
    float peak=fp32((H)max2);
    float inv=peak==0?0:7.f/peak;
    U q=winner==l?8u:(U(__float2int_rn(fp32((H)raw)*inv))&15u);
    q<<=4*(l&7);
    #pragma unroll
    for(int r=1;r<8;r<<=1)q|=__shfl_xor_sync(ALL,q,r);
    if(!(l&7))wire[n*4+g*4+(l>>3)]=q;
}
extern "C" __global__ void dqr(const U* wire,H* y,int n,int width,int stride){
    U tid=blockIdx.x*blockDim.x+threadIdx.x, g=tid>>5,l=tid&31;
    if(g>=4*n)return;
    U group=g>>2;
    U header=wire[g];
    U packed=wire[n*4+g*4+(l>>3)];
    int q=int(packed<<(28-4*(l&7)))>>28;
    H v=q==-8?(H)(header>>16):fp16(q*(fp32((H)(header&32767u))*(1.f/7.f)));
    y[((group/width)*stride+group%width)*128+(g&3)*32+l]=v;
}

extern "C" __global__ void qt(const H* x,U* wire,int n,int width,int stride){
    U tid=blockIdx.x*blockDim.x+threadIdx.x, g=tid>>5, l=tid&31;
    if(g>=4*n)return;
    U group=g>>2;
    U raw=x[((group/width)*stride+group%width)*128+(g&3)*32+l];
    U mag=raw&32767u, max1=mag;
    #pragma unroll
    for(int k=16;k;k>>=1)max1=max(max1,__shfl_xor_sync(ALL,max1,k));
    U winner=__ffs(__ballot_sync(ALL,mag==max1))-1;
    U outlier=__shfl_sync(ALL,raw,winner);
    U max2=winner==l?0:mag;
    #pragma unroll
    for(int k=16;k;k>>=1)max2=max(max2,__shfl_xor_sync(ALL,max2,k));
    if(l==0)wire[g]=(outlier<<16)|max2;
    float peak=fp32((H)max2);
    float inv=peak==0?0:7.f/peak;
    // One signed 4-bit main code and an exact 2-bit signed correction in quarter steps.
    int fine=__float2int_rn(fp32((H)raw)*(inv*4.f));
    if(winner==l)fine=0;
    int coarse=(fine+2)>>2;
    U q=winner==l?8u:(U(coarse)&15u);
    U residue=(U(fine-4*coarse)&3u)<<(2*(l&15));
    #pragma unroll
    for(int r=1;r<16;r<<=1)residue|=__shfl_xor_sync(ALL,residue,r);
    if(!(l&15))wire[n*20+g*2+(l>>4)]=residue;
    q<<=4*(l&7);
    #pragma unroll
    for(int r=1;r<8;r<<=1)q|=__shfl_xor_sync(ALL,q,r);
    if(!(l&7))wire[n*4+g*4+(l>>3)]=q;
}
extern "C" __global__ void dqt(const U* wire,H* y,int n,int width,int stride){
    U tid=blockIdx.x*blockDim.x+threadIdx.x, g=tid>>5,l=tid&31;
    if(g>=4*n)return;
    U group=g>>2;
    U header=wire[g];
    U packed=wire[n*4+g*4+(l>>3)];
    int q=int(packed<<(28-4*(l&7)))>>28;
    U residue=wire[n*20+g*2+(l>>4)];
    int signed_residue=int(residue<<(30-2*(l&15)))>>30;
    H v=q==-8?(H)(header>>16):fp16((4*q+signed_residue)*(fp32((H)(header&32767u))*(1.f/28.f)));
    y[((group/width)*stride+group%width)*128+(g&3)*32+l]=v;
}
