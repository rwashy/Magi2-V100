// One warp per row. Pad bitsets to whole 1024-block segments, never pad tokens.
extern "C" __global__ void bitset_blocks(const unsigned char* mask, U* words,int n,int width,int pitch){
    unsigned g=(blockIdx.x*blockDim.x+threadIdx.x)>>5, l=threadIdx.x&31;
    if(g>=n)return;
    const unsigned char* ptr=mask+g*(width+1);
    for(int b=0;b<pitch;b++){
        int j=b*32+l;
        U w=__ballot_sync(0xffffffffu,j<width && ptr[j]);
        if(l==(b&31))words[pitch*g+b]=w;
    }
}
extern "C" __global__ void unroll_blocks(const U* words,int* selected,unsigned char* mask,
                                    int blocks,int start,int pitch,int cols,int width,int stride){
    unsigned g=(blockIdx.x*blockDim.x+threadIdx.x)>>5, l=threadIdx.x&31;
    if(g>=16*blocks)return;
    int row=g%blocks+start, head=g/blocks;
    int* out=selected+(head*pitch+row)*cols;
    const U* p=words+(head*width+row)*stride;
    int end=2*width;
    for(int base=stride-32;base>=0;base-=32){
        U w=p[base+l],prefix=__popc(w);
        #pragma unroll
        for(int jump=1;jump<32;jump*=2){
            U a=__shfl_up_sync(0xffffffffu,prefix,jump);
            if(l>=jump)prefix+=a;
        }
        end-=2*__shfl_sync(0xffffffffu,prefix,31);
        int idx=end+2*(prefix-__popc(w));
        U bits=w;
        while(w){
            int x=(base+l)*32+__ffs(w)-1;
            out[idx++]=x*2; out[idx++]=x*2+1;
            w&=w-1;
        }
        #pragma unroll
        for(int b=0;b<32;b++){
            U packed=__shfl_sync(0xffffffffu,bits,b);
            int col=(base+b)*32+l;
            if(col<width)mask[g*width+col]=(packed>>l)&1u;
        }
    }
    if(!l)out[0]=end;
}
