"""One ownership range per group. No output tensor beyond the consumed query."""
import torch
from geometry import N
from twins import Flash,stamp
from exact import Core
class Ranges(Flash):
    def __init__(self,fn,width):
        super().__init__(fn,32)
        self.width=width
        self.widths=[]
    def __call__(self,q,k,v,sinks,valid,**kw):
        assert valid==N and q.is_contiguous() and kw['reuse_query']
        assert q.shape==(valid,64,128) and k.shape==v.shape==(valid,8,128)
        src=(q[:,32:],k[:,4:],v[:,4:],sinks[32:])
        t0=stamp()
        self.forward+=sum(x.nbytes for x in src)
        aux=[x.contiguous().to('cuda:1',non_blocking=True) for x in src]
        t1=stamp()
        chosen=[]
        def run(a,b,c,g):
            width=self.width
            if width==32:
                free,_=torch.cuda.mem_get_info(a.device)
                if free<3*2**30:width=16
            chosen.append(width)
            for pos in range(0,32,width):
                sl=slice(pos,pos+width)
                kv=slice(pos//8,(pos+width)//8)
                self.fn.group(a[:,sl],b[:,kv],c[:,kv],g[sl],a[:,sl])
        with torch.cuda.device(1):
            u=stamp()
            run(*aux)
            w=stamp()
        run(q,k,v,sinks)
        t2=stamp()
        self.reverse+=aux[0].nbytes
        q[:,32:].copy_(aux[0].to('cuda:0',non_blocking=True))
        self.units.append((t0,t1,t2,stamp(),u,w))
        self.widths.append(chosen)
        return q
def exact_path(ops,name):
    if name=='reference':return Flash(Core(ops,'bm128_kv'),32)
    assert name in ('wide32','direct32','direct16')
    return Ranges(Core(ops,'bm128_kv' if name=='wide32' else 'bm128'),int(name[-2:]))
