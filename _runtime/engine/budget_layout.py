"""Private resident layout, preserving the read-only aligned reader and all original budgets."""
import threading,psutil,torch
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as clock
from queue2 import Resident
from overlap import Readers
from scheduler import arena,remaining
from quotas import resident_pages,design,prior,PAGE,GiB
from view_ranges import extend
from io_layout import book as ranges,rebalance

class Layout(Resident):
    def __init__(self,engine,check,wide,policy,params):
        self.params=params
        super().__init__(engine,check,384)
        self.wide=wide
        self.policy=policy
        self.extended=wide or policy=='mapped'
        self.engine=engine
        self.p=prior()
        self.balancing=[]
        self.budgets=[]
        self.placement=[]
        self.forecast=[]
    def bind(self,l):
        super().bind(l)
        l.owner=self
        l.layout=self.layouts[l.d]
        l.costs=self.p.copy()
        l.init_adaptation()
    def prepare(self):
        t=clock()
        proc=psutil.Process()
        nd=self.device_count
        if arena.slabs:raise RuntimeError('expected private arena')
        assert nd==2
        self.capacity=resident_pages(self.desired,remaining(),nd,4992 if self.extended else 0,self.reserved_heads//nd)
        n=self.capacity-self.reserved_heads//nd
        if n<=0:raise MemoryError('host reserve')
        # WDDM also charges the process for device memory. A part of the
        # ordinary host allocation is re-backed by read-only model file views.
        free=[torch.cuda.mem_get_info(d)[0] for d in range(nd)]
        requested=[0,0]
        guard=(14.,14.)
        if any(v*PAGE+int(g*GiB)>b for v,b,g in zip(requested,free,guard)):
            raise MemoryError(('fixed-shape startup reserve',free,requested,guard))
        more=self.params.get('map_add',0)
        self.layouts=[]
        for d in range(nd):
            a,g,m=extend(design(n,self.extended),more)
            self.layouts.append((rebalance(a),g,m))
        self.engine.dev=sum(requested)
        self.allocation=dict(before=free,requested=requested,layouts=self.layouts,prior=self.p,
                             anonymous_pages=n*nd,mapped=sum(sum(z[2].values()) for z in self.layouts),
                             reserved=self.reserved_heads,limit=self.desired,actual=self.capacity)
        for d in range(nd):
            self.gdata[d]=torch.empty(requested[d],PAGE,dtype=torch.uint8,device=d)
            slab=torch.empty(self.capacity,PAGE,dtype=torch.uint8,device='cpu')
            arena.slabs[d]=slab
            self.ptrs.append(slab.data_ptr())
        jobs={'cpu':[],'gpu':[],'map':[]}
        for d in range(nd):
            for kind,i,ids in ranges(self.layouts[d],d,more):
                if kind=='map':
                    jobs[kind].append((i,d,ids))
                    continue
                dest=self.keys[d] if kind=='cpu' else self.gkeys[d]
                for j in range(0,len(ids),64):
                    batch=ids[j:j+64]
                    jobs[kind].append((i,d,batch,len(dest)))
                    for k in batch:dest[i*4096+k]=len(dest)
            assert len(self.keys[d])==n and len(self.gkeys[d])==requested[d] and self.keys[d].keys().isdisjoint(self.gkeys[d])
        for d in range(nd):
            # Each lookahead writes strictly after all permanent slots.
            assert len(self.keys[d])<=self.capacity-self.reserved_heads//nd
        io0=proc.io_counters()
        low=remaining()
        if low<14*GiB:raise MemoryError('preload reserve')
        readers=Readers(self.src,depth=5,mib=8)
        # At most three batches in pinned host storage. A blocking copy only
        # consumes its own worker until the device has accepted the page data.
        import threading
        tls=threading.local()
        def fill(task):
            i,d,batch,index=task
            if gpu:
                if not hasattr(tls,'buf'):tls.buf=torch.empty(64,PAGE,dtype=torch.uint8,pin_memory=True)
                addr=tls.buf.data_ptr()
            else:addr=self.ptrs[d]+index*PAGE
            cold=[-1]*len(batch)
            readers.read(i,addr,None,0,batch,cold,cold,None)
            if gpu:
                with torch.inference_mode(), torch.cuda.device(d):
                    self.gdata[d][index:index+len(batch)].copy_(tls.buf[:len(batch)])
        try:
            with ThreadPoolExecutor(3) as pool:
                for kind in ('cpu','gpu'):
                    gpu=kind=='gpu'
                    queue=sorted(jobs[kind],key=lambda x:(x[0],x[2][0]))
                    for j in range(0,len(queue),48):
                        self.check()
                        low=min(low,remaining())
                        if low<11*GiB:raise MemoryError('preload reserve')
                        list(pool.map(fill,queue[j:j+48]))
            for d in range(nd):torch.cuda.synchronize(d)
            direct_s=clock()-t
            # PrefetchVirtualMemory is advisory. Never mark mapping hints as direct SSD reads.
            count=ok=0
            for i,d,ids in sorted(jobs['map']):
                if remaining()<11*GiB:raise MemoryError('reserve for mapped pages')
                self.check()
                key=i*4096+ids[0]
                elapsed,success=self.shelves[d].start(i,key,len(ids),True)
                ok+=int(success)
                count+=len(ids)
                for j,k in enumerate(ids):
                    self.mapkeys[d][i*4096+k]=self.capacity+j
            for d in range(nd):
                assert self.mapkeys[d].keys().isdisjoint(self.keys[d]) and self.mapkeys[d].keys().isdisjoint(self.gkeys[d])
            touch={}
            if self.params.get('touch'):
                from touch_views import fill as populate
                touch=populate(self,False)
            io1=proc.io_counters()
            assert io1.write_bytes==io0.write_bytes
            self.stat=dict(readers.stats(),seconds=clock()-t,direct_s=direct_s,pages=(n*nd+sum(requested))+count,
                    cpu_pages=n*nd,gpu_pages=sum(requested),map_pages=count,hint_ok=ok,hint_bytes=count*PAGE,
                    mapped_touch=touch,commit_or_free_min=low,process_read=io1.read_bytes-io0.read_bytes,write_bytes=0)
            assert count==self.allocation['mapped'] and ok==len(jobs['map'])
            assert self.stat['read_pages']==(n*nd+sum(requested)) and self.signature()==self.version
        except BaseException:
            arena.slabs.clear()
            self.gdata.clear()
            raise
        finally:readers.close()
