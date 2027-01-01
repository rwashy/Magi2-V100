// SM70. Bound the working set of four FP16 residual streams. All products
// of two finite FP16 values are exactly representable in float.
typedef unsigned short H;
__device__ __forceinline__ H pack(float a) { H b; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(b):"f"(a)); return b; }
__device__ __forceinline__ float val(H a) { float b; asm("cvt.f32.f16 %0, %1;" : "=f"(b):"h"(a));return b; }
__device__ __forceinline__ float dot(const H* r,float a,float b,float c,float d,int order){
 float x=val(r[0])*a,y=val(r[1])*b,z=val(r[2])*c,w=val(r[3])*d;
 if(order==1) return (x+y)+(z+w);
 if(order==2) return (x+z)+(y+w);
 if(order==3) return ((x+z)+y)+w;
 if(order==4) return (x+w)+(y+z);
 return ((x+y)+z)+w;
}
extern "C" __global__ void mix(H* streams,const H* matrix,H* out,const H* gate,int mode,int order){
 const unsigned idx=blockIdx.x*256u+threadIdx.x;
 const unsigned t=idx/6144u;
 // The last row of 115475 x 24576 is past INT_MAX.
 H* p=streams+t*24576u+idx%6144u;
 float a=val(p[0]),b=val(p[6144]),c=val(p[12288]),d=val(p[18432]);
 if(!mode){out[idx]=pack(dot(matrix+t*4,a,b,c,d,order));return;}
 const float y=val(out[idx]);
 #pragma unroll
 for(int i=0;i<4;i++){
  float m=dot(matrix+t*16+i*4,a,b,c,d,order);
  p[i*6144]=pack(m+val(gate[t*4+i])*y);
 }
}
extern "C" __global__ void correct(const H* raw,const float* mass,H* dest,int heads,int stride){
 unsigned i=blockIdx.x*256u+threadIdx.x;
 unsigned t=i/(heads*128u);
 dest[t*stride+i%(heads*128u)]=pack(val(raw[i])*mass[i/128u]);
}
