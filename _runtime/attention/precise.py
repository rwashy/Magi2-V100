from geometry import B,K
"""Native second attention over centroids of the omitted video columns only."""
from pathlib import Path
import time,math,ctypes as c
from integration import torch,V,D,SCALE,P
from compensate import mean_square
ROWS=64
def compress(q,k,v,aux,rows=ROWS):
    # All Q heads share the key summaries within one 8:1 group.
    # Only the mask is shared over 128 Q rows. Each token scores its own centroids.
    _,_,_,mask=aux
    nk=V//rows
    def tile(x):return x[:V].view(nk,rows,2,128)
    km=tile(k).mean(1,dtype=torch.float32).transpose(0,1).contiguous()
    vm=tile(v).mean(1,dtype=torch.float32).transpose(0,1).contiguous()
    kvar=torch.linalg.vector_norm(tile(k),dim=1,dtype=torch.float32).square_().mul_(1./rows).transpose(0,1)
    kvar.sub_(km.square()).clamp_min_(0.)
    q2=mean_square(q).reshape(2,(8*B),D)
    bias=torch.bmm(q2,kvar.transpose(1,2)).mul_(.5/D).clamp_(0.,.5).mul_(1./SCALE)
    bias=bias.view(16,B,B,128//rows)
    bias.masked_fill_(mask.unsqueeze(-1),-1.e8)
    return km.half(),vm.half(),bias.view(16,B,nk)
class Precise:
    def __init__(self):
        self.lib=c.CDLL(str(Path(__file__).with_name('build')/'rowmass.dll'))
        self.forward=self.lib.forward
        self.forward.argtypes=[P]*5+[c.c_int]*3+[P,c.c_float,P]
        self.forward.restype=c.c_int
        self.combine=self.lib.combine_rows
        self.combine.argtypes=[P]*5+[c.c_int,c.c_int,c.c_int,c.c_float,P]
        self.combine.restype=c.c_int
    def apply(self,ops,q,k,v,raw,lse,sinks,dest,aux):
        t=time.perf_counter()
        kc,vc,shift=compress(q,k,v,aux)
        assert kc.shape==vc.shape==(2,V//ROWS,D) and shift.shape==(16,B,V//ROWS)
        assert q.stride(0) in (4096,8192) and q.data_ptr()==dest.data_ptr()
        assert all(z.is_contiguous() for z in (kc,vc,shift,raw,lse))
        extra=torch.empty((16,V),device=q.device,dtype=torch.float32)
        stream=torch.cuda.current_stream().cuda_stream
        sink=sinks.float().contiguous()
        u=time.perf_counter()
        rc=self.forward(*[x.data_ptr() for x in (q,kc,vc,dest,extra)],V,q.stride(0),V//ROWS,shift.data_ptr(),SCALE,stream)
        if rc:raise RuntimeError(('SM70 complement',rc))
        a=time.perf_counter()
        rc=self.combine(*[x.data_ptr() for x in (dest,raw,lse,sink,extra)],q.stride(0),len(q),V,math.log(ROWS),stream)
        if rc:raise RuntimeError(('SM70 blend',rc))
        ops.correct(raw[V:],(lse.T[V:]-sink).sigmoid(),dest[V:])
        return dict(moments=u-t,complement=a-u,blend=time.perf_counter()-a)
