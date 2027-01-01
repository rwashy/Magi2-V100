"""Budget adjustments at step boundaries. New entries use already demanded pages.
Never copy activations to storage. Only logs and hash checks leave the process.
"""
from collections import Counter,defaultdict
from time import perf_counter as clock
from statistics import mean
import torch
from scheduler import remaining
from quotas import pressure,transfers,PAGE,GiB,layers,outer

def ordered(data):return sorted(data.items(),key=lambda pair:pair[1])
def summarize(bank,limit):
    used=Counter(k//4096 for k,v in bank.items() if v<limit)
    return [used[i] for i in layers]
def slide(bank,donor,count,limit,prefer):
    # Only reclaim slots from the real slab. Never modify a file-backed map.
    candidates=ordered({k:v for k,v in bank.items() if k//4096==donor and v<limit})
    avail=[]
    for j in range(len(candidates)-count+1):
        a,x=candidates[j];b,y=candidates[j+count-1]
        if y-x==b-a==count-1:avail.append(j)
    if not avail:return []
    if prefer is None:pick=avail[-1]
    else:pick=min(avail,key=lambda j:prefer(candidates[j][0],count))
    evict=candidates[pick:pick+count]
    assert all(k==evict[0][0]+i and v==evict[0][1]+i for i,(k,v) in enumerate(evict))
    return evict

def select(jobs,n,priority=None,min_expert=0):
    # Refills must have come from cold demand. Prefer one physical run,
    # selecting only missing pages, not prefix, mapping or cross-layer reads.
    available=[]
    for t,(keys,origin,save,hits,put) in enumerate(jobs):
        available.extend((k,t,j) for j,k in enumerate(keys) if origin[j]==-1 and k%2048>=min_expert)
    assert len(available)>=n
    if not n:return []
    chunks=[]
    for s,(k,_,_) in enumerate(available[:len(available)-n+1]):
        if available[s+n-1][0]-k==n-1:chunks.append(s)
    if not chunks:return available[-n:]
    first=chunks[-1] if priority is None else max(chunks,key=lambda j:priority(available[j][0],n))
    return available[first:first+n]

class Moving:
    def init_adaptation(self):
        self.future_slots={}
        self.guard_cooldown=0
        self.pre_gpu=self.dev.index
        self.preference=None
        self.budget_start=0
        self.load_hint=None
    def record_banks(self,step):
        host=self.host.index;gpu=self.dev.index
        direct=len(self.host.data)-224
        a=summarize(host,direct);g=summarize(gpu,len(self.dev.data))
        assert sum(a)==direct and sum(g)==len(self.dev.data)
        assert len(host)==direct+len(self.mapped) and not self.prefetched
        assert host.keys().isdisjoint(gpu)
        # File-backed slots use (layer, row) whereas anonymous slots are global.
        assert len({v for v in host.values() if v<direct})==direct
        assert len({(k//4096,v) for k,v in self.mapped.items()})==len(self.mapped)
        assert len(set(gpu.values()))==len(gpu)
        assert max(gpu.values())<len(self.dev.data)
        assert all(self.mapped[k]==host[k] for k in self.mapped)
        self.owner.placement.append(dict(lane=self.d,step=step,cpu=a,gpu=g,elapsed=clock()-self.budget_start))
    def rebalance(self):
        start=clock()
        assert not self.future_slots and not self.running and not self.work
        observed=pressure(self.log,self.rounds-1)
        for i in layers:self.costs[i]=.65*observed[i]+.35*self.costs[i]
        todo=transfers(self.costs,self.rounds,self.layout,self.load_hint)
        jobs=[]
        for kind,lo,hi,n in todo:
            gpu=kind=='gpu'
            bank=self.dev if gpu else self.host
            items=slide(bank.index,lo,n,len(bank.data)-(0 if gpu else 224),self.preference)
            if not items:continue
            for k,v in items:
                assert bank.index.pop(k)==v and k not in self.mapped
                self.used.discard(k)
            assert hi not in self.future_slots
            self.future_slots[hi]=(gpu,[v for _,v in items])
            jobs.append([kind,lo,hi,len(items),round(self.costs[hi]-self.costs[lo],6)])
        self.owner.balancing.append(dict(lane=self.d,step=self.rounds,gap=observed,score=self.costs,
                     moves=jobs,elapsed=clock()-start))
        self.costs=self.costs.copy()
    def enter(self,i):
        super().enter(i)
        if i==0:
            if self.rounds>1 and self.owner.policy not in ('fixed','control'):self.rebalance()
            if self.rounds==1:
                self.budget_start=clock()
                self.record_banks(0)
    def plan(self,rows,H,E):
        if self.layer not in self.future_slots:
            yield from super().plan(rows,H,E)
            return
        jobs=list(super().plan(rows,H,E))
        begin=clock()
        isgpu,slots=self.future_slots.pop(self.layer)
        ids=select(jobs,len(slots),self.preference,512 if self.preference is not None else 0)
        bank=self.dev if isgpu else self.host
        assert len(ids)==len(slots)
        for (key,t,pos),dst in zip(ids,slots):
            assert key not in self.host.index and key not in self.dev.index
            keys,origin,save,hits,put=jobs[t]
            assert keys[pos]==key and origin[pos]==save[pos]==-1
            bank.index[key]=dst
            if isgpu:put.append((pos,dst))
            else:save[pos]=dst
            self.used.add(key)
        self.stats['admit_gpu' if isgpu else 'admit_ram']+=len(ids)
        self.stats['refill_plan_s']+=clock()-begin
        yield from jobs
    def finish(self):
        super().finish()
        if self.layer==39:
            self.budget_start=clock()
            assert not self.future_slots
            self.record_banks(self.rounds)
    def budget(self,forced=False):
        t=clock()
        d=self.device
        free,total=torch.cuda.mem_get_info(d)
        alloc=torch.cuda.memory_allocated(d)
        reserved=torch.cuda.memory_reserved(d)
        host=remaining()
        trim=False
        after=free
        self.guard_cooldown=max(self.guard_cooldown-1,0)
        # Preserve the established guard on the matched-budget comparison.
        if not self.owner.wide:
            super().budget(forced)
        else:
            # Fixed geometry only. Keep 2 GiB soft, 1.5 GiB hard reserve for
            # each device. Abort the comparison on pressure, never spill.
            if free<2*GiB and reserved-alloc>=256*2**20 and (not self.guard_cooldown or free<1.55*GiB):
                with torch.cuda.device(d):torch.cuda.empty_cache()
                self.guard_cooldown=10
                after,_=torch.cuda.mem_get_info(d)
                trim=True
            if forced or after<1.5*GiB or host<10*GiB:
                raise MemoryError('Not enough WDDM headroom for validated fixed layout')
        if len(self.dev.data)!=sum(self.layout[1].values()) or len(self.host.data)!=self.owner.capacity:
            raise MemoryError('Pressure changed the fixed cache control')
        self.owner.budgets.append(dict(lane=self.d,at=len(self.owner.budgets)//2,free=free,after=after,
            allocated=alloc,reserved=reserved,remaining=host,trim=trim,elapsed=clock()-t))
