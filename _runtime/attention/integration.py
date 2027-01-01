from geometry import B,K
"""Direct 8:1 GQA. Full video blocks with a dense mixed tail."""
from pathlib import Path
import ctypes as c,torch,hashlib,time
from policy import layout
from exact import Core
from twins import stamp
here=Path(__file__).resolve().parent
from geometry import V,ROWS,COLS
from geometry import N,STEPS
D=128
P=c.c_void_p
SCALE=D**-.5

def select(q,k,layer,mode):
    qm=q[:V].view(B,128,16,D).mean(1,dtype=torch.float32).transpose(0,1)
    km=k[:V].view(B,128,2,D).mean(1,dtype=torch.float32).transpose(0,1)
    score=torch.bmm(qm.reshape(2,(8*B),D),km.transpose(1,2)).reshape(16,B,B)
    # Reserve the query's own block under all budgets.
    score.diagonal(dim1=1,dim2=2).fill_(float('inf'))
    fixed=mode=='fixed'
    median,gap=(round(.75*B),0) if fixed else layout(layer,mode)
    span=15*gap//2
    maxk=median+span
    top=score.topk(maxk,dim=2,sorted=not fixed)
    if fixed:
        heads=torch.full((16,),round(.75*B),device=q.device,dtype=torch.int32)
        indices=top.indices.sort(2).values.int()
        risk=torch.zeros_like(heads,dtype=torch.float32)
    else:
        # Conditional omitted mass among other video blocks. Larger tail -> more compute.
        score.diagonal(dim1=1,dim2=2).fill_(float('-inf'))
        score.mul_(SCALE)
        prob=score.softmax(-1)
        risk=(1-prob.gather(2,top.indices[:,:,:median]).sum(-1)).mean(-1)
        rank=risk.argsort(stable=True).argsort(stable=True)
        heads=(median-span+gap*rank).int()
        invalid=torch.arange(maxk,device=q.device)[None,None,:]>=heads[:,None,None]
        indices=top.indices.int().masked_fill_(invalid,-1).sort(-1).values
    selected=torch.arange(COLS,device=q.device,dtype=torch.int32).expand(16,ROWS,COLS).contiguous()
    # The native block uses an ascending 64-key list, traversed in reverse.
    start=K-2*maxk
    selected[:,:B,start:K:2]=indices*2
    selected[:,:B,start+1:K:2]=indices*2+1
    if not fixed:selected[:,:B,0]=(K-2*heads[:,None])
    aux=None
    if mode in ('warm','comp','focus','fine','early','earlyfine'):
        # Missing blocks only. A sentinel prevents invalid prefix entries
        # from accidentally masking physical key block zero.
        mask=torch.zeros((16,B,(B+1)),device=q.device,dtype=torch.bool)
        mask.scatter_(2,indices.long()+1,True)
        aux=(qm,km,score,mask[:,:,1:])
    return selected,heads,risk,aux

class Sparse(Core):
    def __init__(self,ops,mode):
        super().__init__(ops,'bm128')
        assert mode in ('fixed','adapt','comp','warm','focus','fine','early','earlyfine')
        self.host=[]
        self.warmup=[]
        self.mode=mode
        self.native=here/'build/routed_flex.dll'
        self.lib=c.CDLL(str(self.native))
        self.call=self.lib.forward
        self.call.restype=c.c_int
        self.call.argtypes=[P]*5+[c.c_int]*3+[P,c.c_float,P]
        self.pending=[]
        self.detail=[]
        self.recipe=None
        self.cut=0
        self.records=[]
        if mode in ('fine','earlyfine'):
            from precise import Precise
            self.comp=Precise()
    def group(self,q,k,v,sinks,dest):
        pos=len(self.timing)
        layer=(pos//4)%40
        d=q.device.index
        head=(32,48,0,16)[pos%4] if len(self.mapping)==1 else 32*d+16*(pos%2)
        assert d==(0 if len(self.mapping)==1 else int(pos%4<2)) and layer<40
        assert q.shape==dest.shape==(N,16,D) and k.shape==v.shape==(N,2,D)
        assert q.stride()==dest.stride()==((4096 if d else 8192),D,1)
        assert all(x.device==q.device and x.dtype==torch.float16 for x in [q,k,v,dest])
        assert torch.cuda.current_device()==d and dest.data_ptr()==q.data_ptr()
        if self.recipe!='floor' and self.mode!='fixed' and layout(layer,self.mode)[0]==B:
            super().group(q,k,v,sinks,dest)
            self.pending.append((layer,d,head,None,None,None,None))
            return
        a=stamp()
        host0=time.perf_counter()
        if self.recipe:
            from dynamic import select_dynamic
            ids,counts,risk,aux=select_dynamic(q,k,layer,self.recipe,pos//160+1,self.cut,self.records)
        else:ids,counts,risk,aux=select(q,k,layer,self.mode)
        ku,vu=[z.transpose(0,1).contiguous() for z in (k,v)]
        raw=torch.empty((N,16,D),device=d,dtype=torch.float16)
        lse=torch.empty((16,N),device=d,dtype=torch.float32)
        b=stamp()
        host1=time.perf_counter()
        rc=self.call(*[x.data_ptr() for x in (q,ku,vu,raw,lse)],N,q.stride(0),
                     K-2*round(.75*B) if self.mode=='fixed' else 0,ids.data_ptr(),SCALE,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(('SM70 sparse',rc))
        mid=stamp()
        host2=time.perf_counter()
        if aux is None:
            self.ops.correct(raw,(lse.T-sinks).sigmoid(),dest)
        else:
            detail=self.comp.apply(self.ops,q,k,v,raw,lse,sinks,dest,aux)
            self.host.append(dict(layer=layer,head=head,gpu=self.mapping[d],prepare=host1-host0,launch=host2-host1,
                                  finish=time.perf_counter()-host2,detail=detail))
        end=stamp()
        self.timing.append((d,a,mid,end))
        self.pending.append((layer,d,head,counts,risk,a,b))
    def times(self):
        assert len(self.pending)==len(self.timing)==STEPS*160
        for i,(layer,d,head,counts,risk,a,b) in enumerate(self.pending):
            _,start,mid,end=self.timing[i]
            self.detail.append(dict(step=1+i//160,layer=layer,d=d,head=head,
                heads=[B]*16 if counts is None else counts.tolist(),risk=None if risk is None else risk.tolist(),
                prepare_ms=0. if b is None else a.elapsed_time(b),
                core_ms=(b if b is not None else start).elapsed_time(mid),merge_ms=mid.elapsed_time(end)))
        return super().times()
