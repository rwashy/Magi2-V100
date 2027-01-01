// SM70 unpack. Each thread expands four packed bytes to 8 FP16 values.
// Source is either one canonical 1,591,296-byte row or a 4-offset row table.
// All matrix offsets are 4-byte aligned. No arithmetic reduction is reordered.
__device__ __forceinline__ unsigned short half_rn(float x) {
    unsigned short result;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(x));
    return result;
}
__device__ __forceinline__ unsigned int pair4(unsigned int x, float s) {
    int lo = int(x & 15u), hi = int((x >> 4) & 15u);
    unsigned int a = half_rn(float(lo >= 8 ? lo-16 : lo) * s);
    unsigned int b = half_rn(float(hi >= 8 ? hi-16 : hi) * s);
    return a | (b<<16);
}
extern "C" __global__ void from_fields(const unsigned char* in,
                                      uint4* gate, uint4* down, int table) {
    const int expert=blockIdx.y;
    // 4096 rows of 256 bytes, then 512 rows of 1024 bytes.
    const int tid=blockIdx.x*256+threadIdx.x;
    const bool second=tid>=262144;
    const int k=tid-(second?262144:0);
    const int row=second ? k/256 : k/64;
    int off=expert*1591296+(second?1064960:0);
    int scaleOffset=expert*1591296+(second?1589248:1048576);
    if(table) {
        const int* offsets=(const int*)in+expert*4+(second?2:0);
        off=offsets[0];
        scaleOffset=offsets[1];
    }
    const float scale=((const float*)(in+scaleOffset))[row];
    const unsigned int b=((const unsigned int*)(in+off))[k];
    uint4 y=make_uint4(pair4(b,scale),pair4(b>>8,scale),pair4(b>>16,scale),pair4(b>>24,scale));
    if(second) down[expert*131072+k]=y;
    else gate[expert*262144+k]=y;
}
