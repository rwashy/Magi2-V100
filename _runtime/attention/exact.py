"""Dense full-range Flash with GQA and the original LSE-based attention sink."""
import torch,hashlib
from pathlib import Path
from twins import stamp
from geometry import N
def research():
    p=Path(__file__).resolve().parents[1]/'native'/'bm128.cp312-win_amd64.pyd'
    with p.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest().upper()=='848249EA1AA6112079262C1292CDD3A164538EA8A6673CA96D57A0907025C883'
    torch.ops.load_library(str(p))

def apply(q,k,v,cuq,cuk,method):
    n,h,w=q.shape
    assert w==128 and h//8==k.shape[1] and k.shape==v.shape
    assert q.stride(-1)==k.stride(-1)==v.stride(-1)==1
    if method.endswith('_kv'):
        k,v=(z.transpose(0,1).contiguous().transpose(0,1) for z in [k,v])
    if method.startswith('bm128'):
        op=torch.ops.h3_v100_research_flash_bm128_cuda.varlen_fwd_tile_debug
        out,lse,*_=op(q,k,v,None,cuq,cuk,n,len(k),128**-.5,3)
    else:
        op=torch.ops.comfy_v100_flash_attn_cuda.varlen_fwd
        out,lse,*_=op(q,k,v,None,cuq,cuk,None,None,None,None,n,len(k),0.,128**-.5,False,False,-1,-1,0.,False,1,None)
    return out,lse.reshape(-1,lse.shape[-1])[:,:n]

class Core:
    def __init__(self,ops,method):
        self.ops=ops
        self.method=method
        self.cu={}
        self.timing=[]
        if method.startswith('bm128'):research()
        for d in range(torch.cuda.device_count()):
            with torch.cuda.device(d):
                self.cu[d]=torch.tensor([0,N],dtype=torch.int32,device=d)
    def group(self,q,k,v,sinks,dest):
        start=stamp()
        assert len(q)==len(k)==N
        cu=self.cu[q.device.index]
        raw,lse=apply(q,k,v,cu,cu,self.method)
        mid=stamp()
        mass=(lse.T-sinks).sigmoid()
        self.ops.correct(raw.contiguous(),mass,dest)
        self.timing.append((q.device.index,start,mid,stamp()))
    def __call__(self,q,k,v,sinks,valid):
        assert valid==len(q) and q.shape[1:]==(32,128) and k.shape[1:]==(4,128)
        dest=torch.empty_like(q)
        for j in range(2):
            qh=slice(j*16,j*16+16)
            kh=slice(j*2,j*2+2)
            self.group(q[:,qh],k[:,kh],v[:,kh],sinks[qh],dest[:,qh])
        return dest
    def times(self):
        return [[d,a.elapsed_time(b)*.001,b.elapsed_time(c)*.001] for d,a,b,c in self.timing]
