"""Read-only weight scheduler. One exclusive sampling lease. No cached validity survives a request."""
import ctypes as ct
import threading
from common import *
from storage import StreamLane
GiB=1024**3
class Status(ct.Structure):
    _fields_=[('length',ct.c_uint32),('load',ct.c_uint32)]+[(k,ct.c_uint64) for k in
        'totalPhys availPhys totalPageFile availPageFile totalVirtual availVirtual extended'.split()]
def remaining():
    s=Status();s.length=ct.sizeof(s)
    if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(s)):raise ct.WinError()
    return min(s.availPhys,s.availPageFile)
class Arena:
    def __init__(self):
        self.lock=threading.Lock()
        self.slabs={}
    def layout(self,nd,n):
        for key in list(self.slabs):
            if key>=nd or len(self.slabs[key])!=n:del self.slabs[key]
        allowance=remaining()-12*GiB
        if allowance<0:
            self.slabs.clear()
            allowance=remaining()-12*GiB
        available=max(0,allowance//PAGE)+sum(len(x) for x in self.slabs.values())
        target=min(n,available//nd)
        if target<n:self.slabs.clear()
        return target
    def release(self):
        with self.lock:self.slabs.clear()
arena=Arena()

class Advisor:
    """Per-head first two groups, in physical order. Past IDs never become current routing decisions."""
    def __init__(self):
        self.groups=[]
    def update(self,groups):
        self.groups=groups[:2]

class ScheduledLane(StreamLane):
    def __init__(self,d,host,dev,source):
        super().__init__(d,0,dev,source)
        self.d=d
        try:
            if d in arena.slabs:self.stats['reused_host_pages']=host
            else:arena.slabs[d]=torch.empty(host,PAGE,dtype=torch.uint8)
            self.host.data=arena.slabs[d]
            self.stats['host_capacity']=host
            self.stats['gpu_capacity']=dev
            self.agents={}
            self.pred={}
            self.future=None
            self.bounds={}
            self.stats['predicted_used']=0
            self.stats['predicted']=0
        except BaseException:
            super().close()
            raise
    def budget(self,forced=False):
        if forced or remaining()<10*GiB:
            arena.slabs.pop(self.d,None)
            self.shrink(0,len(self.dev.data))
        super().budget(forced)
        if remaining()<3*GiB:raise MemoryError('Windows physical or commit reserve exhausted')
    def remember(self,i,h,groups):
        self.agents.setdefault(i,{}).setdefault(h,Advisor()).update(groups)
    def enter(self,i):
        # Use existing DMA slots without reducing the ordinary RAM cache.
        if i not in self.agents:return
        candidates=[]
        for agent in self.agents[i].values():
            candidates.extend(agent.groups)
            if len(candidates)>=2:break
        for j,keys in enumerate(candidates[:2]):
            if any(k in self.host.index or k in self.dev.index for k in keys):continue
            if any(self.address(k)!=self.address(keys[0])+u for u,k in enumerate(keys)):continue
            self.pred[(self.step+j)%2]=keys
            self.stats['predicted']+=len(keys)
        if self.pred:self.future=self.pool.submit(self.warm)
    @torch.inference_mode()
    def warm(self):
        for slot,keys in self.pred.items():
            if self.sent[slot] is not None:self.sent[slot].synchronize()
            self.disk.fetch(self.address(keys[0]),self.hostbuf[slot,:len(keys)])
    @torch.inference_mode()
    def fill(self,slot,missing,admit_after):
        # Single FIFO worker. A changed group is served by the ordinary demand path.
        if self.future is not None:self.future.result()
        keys=self.pred.pop(slot,None)
        if keys:
            # Both lists are in physical order. Preserve the intersection if the route changed.
            positions={key:j for j,key in enumerate(keys)}
            hits=[(pos,positions[k],k) for pos,k in missing if k in positions]
            self.stats['predicted_used']+=len(hits)
            dst=self.hostbuf[slot]
            for pos,src,k in hits:
                if pos<src:dst[pos].copy_(dst[src])
            for pos,src,k in reversed(hits):
                if pos>src:dst[pos].copy_(dst[src])
            if len(self.host.index)<len(self.host.data):
                for pos,src,k in hits:
                    if pos>=admit_after:self.host.put(k,dst[pos])
            missing=[(pos,k) for pos,k in missing if k not in positions]
            if not missing:return
        super().fill(slot,missing,admit_after)
    def finish(self):
        if self.future is not None:self.future.result()
        self.pred.clear()
        self.future=None
    def routes(self,x,gate,bias):
        from fused_ops import current
        H,E,D=gate.shape
        # Keep linear on a single head. Batched gate GEMM can change near ties.
        width=2 if H>1 and len(x)<=65536 and torch.cuda.mem_get_info(self.device)[0]>4*GiB else 1
        if E not in self.bounds:self.bounds[E]=torch.arange(-1,E,device=x.device)
        for start in range(0,H,width):
            work=[]
            for h in range(start,min(start+width,H)):
                head=x[:,h].contiguous()
                score=F.linear(head.float(),gate[h])
                if current and 'route' in current.enabled and E==256 and self.surgery is not None and self.surgery.variant(self)=='H':
                    ids,prob,votes=current.route(score,bias[h])
                    self.surgery.apply(self,h,ids,prob,votes)
                    del votes
                else:
                    score=torch.sigmoid(score)
                    ids=(score+bias[h]).topk(8,dim=-1).indices
                    prob=F.normalize(score.gather(1,ids),p=1,dim=-1,eps=1e-12)*5.16
                    if self.surgery is not None:self.surgery.apply(self,h,ids,prob)
                values,order=ids.flatten().sort(stable=True)
                cuts=torch.searchsorted(values,self.bounds[E],right=True).diff()
                work.append((h,x[:,h] if len(x)>65536 and gate.shape[0]==16 else head,prob,order,cuts))
                del score,values,ids
            rows=torch.stack([z[-1] for z in work]).tolist() if len(work)>1 else [work[0][-1].tolist()]
            self.stats['count_transfers']+=1
            self.stats['heads']+=len(work)
            for row,counts in zip(work,rows):
                yield (*row[:4],counts)
