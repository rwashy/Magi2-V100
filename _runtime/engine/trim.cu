// Gate already picked Top8 with bias. We use the actual FP32 coefficients, without bias.
// The launch length is the number of VIDEO rows. All other rows remain bit-identical.
extern "C" __global__ void trim(long long* ids, float* probs, const int* allowed, int n, int policy, int tolerance, int norm){
 int t=blockIdx.x*blockDim.x+threadIdx.x;
 if(t>=n)return;
 int ix=8*t;
 float p[8],sum=0.f; int id[8];
 #pragma unroll
 for(int j=0;j<8;j++){p[j]=probs[ix+j]; sum+=p[j]; id[j]=(int)ids[ix+j];}
 int rank[8];float last2=0.f,last4=0.f;
 #pragma unroll
 for(int j=0;j<8;j++){
  int r=0;
  #pragma unroll
  for(int a=0;a<8;a++)r+=(p[a]>p[j]||(p[a]==p[j]&&a<j));
  rank[j]=r;
  if(r>=6)last2+=p[j];
  if(r>=4)last4+=p[j];
 }
 int k=8; float limit=sum*(tolerance*0.0001f);
 if(policy&1)k=last4<=limit?4:last2<=limit?6:8;
 int mask=0;float kept=0.f;
 #pragma unroll
 for(int j=0;j<8;j++){
  if(rank[j]<k&&(!(policy&2)||allowed[id[j]])){mask|=1<<j;kept+=p[j];}
 }
 if(mask==255)return;
 if(!mask){
  #pragma unroll
  for(int j=0;j<8;j++)if(!rank[j]){mask=1<<j;kept=p[j];}
 }
 float scale=norm&&kept>0.f?sum/kept:1.f;
 #pragma unroll
 for(int j=0;j<8;j++){
   if(mask&(1<<j))probs[ix+j]=scale*p[j];
   else {probs[ix+j]=0.f;ids[ix+j]=256;}
 }
}
