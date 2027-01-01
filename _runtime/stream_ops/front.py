"""Three-tier prefetch with exclusive key sets. GPU slots and anonymous RAM hold the
packed bytes. Extra pages are hints on existing read-only file mappings only.
"""
import ctypes as ct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as clock
import psutil,torch
from prefill import Resident
from lookahead import Early
from mapped_pages import Shelf
from overlap import PAGE,Readers
from scheduler import GiB,remaining,arena

def distribute(total,layers,weights):
    unit=sum(weights)
    n=0
    for i,w in zip(layers,weights):
        a=total*n//unit
        n+=w
        yield i,total*n//unit-a

def plan(ncpu,ngpu,nmap,d,nd):
    """The first head is free for the short-lookahead job. Spread cache across a lane."""
    layers=range(2,38)
    middle=range(13,35)
    H=16//nd
    r=dict(distribute(ncpu,layers,[8 if i in middle else 3 for i in layers]))
    g=dict(distribute(ngpu,middle,[1]*len(middle)))
    for i in layers:
        base=d*H*256
        # CPU, mapped and VRAM runs occupy distinct experts.
        busy=set([0])
        def take(h,n):
            span=range(h,h+(n+255)//256)
            assert not set(span)&busy and 0<=h and h*256+n<=H*256
            busy.update(span)
            return list(range(base+h*256,base+h*256+n))
        if i in middle and nmap:yield 'map',i,take(3 if nd==1 else 2,nmap)
        if i in middle:yield 'gpu',i,take(10 if nd==1 else 5,g[i])
        valid=[h for h in range(H) if h not in busy]
        num=(r[i]+255)//256
        assert num<=len(valid)
        picks=[valid[(j+1)*len(valid)//num-1] for j in range(num)]
        for j,h in enumerate(picks):yield 'cpu',i,take(h,min(256,r[i]-j*256))

class Front(Resident):
    reserved_heads=256
    def __init__(self,engine,check,span=384):
        super().__init__(engine,check)
        nd=self.device_count
        self.gpu=engine.dev//nd
        self.wanted=span//nd
        self.gdata={}
        self.gkeys=[{} for _ in range(nd)]
        self.mapkeys=[{} for _ in range(nd)]
        self.shelves=[Shelf(self.src) for _ in range(nd)]
    def prepare(self):
        t=clock()
        proc=psutil.Process()
        nd=self.device_count
        if arena.slabs:raise RuntimeError('expected private arena')
        self.capacity=min(self.desired,max(0,(remaining()-26*GiB)//(nd*PAGE)))
        n=self.capacity-self.reserved_heads//nd
        if n<=0:raise MemoryError('host reserve')
        v=min(self.gpu,*[max(0,(torch.cuda.mem_get_info(d)[0]-6*GiB)//PAGE) for d in range(nd)])
        for d in range(nd):
            self.gdata[d]=torch.empty(v,PAGE,dtype=torch.uint8,device=d)
            slab=torch.empty(self.capacity,PAGE,dtype=torch.uint8,device='cpu')
            arena.slabs[d]=slab
            self.ptrs.append(slab.data_ptr())
        jobs={'cpu':[],'gpu':[],'map':[]}
        for d in range(nd):
            for kind,i,ids in plan(n,v,self.wanted,d,nd):
                if kind=='map':
                    jobs[kind].append((i,d,ids))
                    continue
                dest=self.keys[d] if kind=='cpu' else self.gkeys[d]
                for j in range(0,len(ids),64):
                    batch=ids[j:j+64]
                    jobs[kind].append((i,d,batch,len(dest)))
                    for k in batch:dest[i*4096+k]=len(dest)
            assert len(self.keys[d])==n and len(self.gkeys[d])==v and self.keys[d].keys().isdisjoint(self.gkeys[d])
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
                if remaining()<11*GiB:break
                self.check()
                key=i*4096+ids[0]
                elapsed,success=self.shelves[d].start(i,key,len(ids),True)
                ok+=int(success)
                count+=len(ids)
                for j,k in enumerate(ids):
                    self.mapkeys[d][i*4096+k]=self.capacity+j
            for d in range(nd):
                assert self.mapkeys[d].keys().isdisjoint(self.keys[d]) and self.mapkeys[d].keys().isdisjoint(self.gkeys[d])
            io1=proc.io_counters()
            assert io1.write_bytes==io0.write_bytes
            self.stat=dict(readers.stats(),seconds=clock()-t,direct_s=direct_s,pages=(n+v)*nd+count,
                    cpu_pages=n*nd,gpu_pages=v*nd,map_pages=count,hint_ok=ok,hint_bytes=count*PAGE,
                    commit_or_free_min=low,process_read=io1.read_bytes-io0.read_bytes,write_bytes=0)
            assert self.stat['read_pages']==(n+v)*nd and self.signature()==self.version
        except BaseException:
            arena.slabs.clear()
            self.gdata.clear()
            raise
        finally:readers.close()

    def bind(self,lane):
        super().bind(lane)
        d=lane.d
        assert len(lane.dev.data)==0
        lane.dev.data=self.gdata.pop(d)
        lane.gpu_prefix=len(lane.dev.data)
        lane.stats['gpu_capacity']=len(lane.dev.data)
        lane.dev.index.update(self.gkeys[d])
        lane.host.index.update(self.mapkeys[d])
        lane.mapped=self.mapkeys[d]
        lane.shelf=self.shelves[d]
        lane.direct_capacity=self.capacity
        lane.pre_gpu=self.gkeys[d]
        lane.readers=MappedIO(lane.readers,lane)

class MappedIO:
    """Copy requested mapped pages straight into the DMA slots already owned by the job."""
    def __init__(self,direct,lane):
        self.direct=direct
        self.lane=lane
    def stats(self):return self.direct.stats()
    def close(self):
        self.direct.close()
        self.lane=None
    def read(self,layer,ptr,host,cap,ids,origin,admit,event):
        lane=self.lane
        items=[(j,k-cap) for j,k in enumerate(origin) if k>=cap]
        if not items:return self.direct.read(layer,ptr,host,cap,ids,origin,admit,event)
        start=clock()
        if event is not None:event.synchronize()
        key,pieces=lane.shelf.catalog[layer]
        assert cap==lane.direct_capacity and len(pieces)==4
        clean=origin.copy()
        for j,k in items:
            assert key+k==layer*4096+ids[j] and 0<=k<len(pieces[0])
            clean[j]=-2
        calls,total,n,_=self.direct.read(layer,ptr,host,cap,ids,clean,admit,None)
        # Each field is a contiguous row of the original read-only view.
        off=0
        for block in pieces:
            src=block.ctypes.data
            unit=block.shape[1]
            for j,k in items:ct.memmove(ptr+j*PAGE+off,src+k*unit,unit)
            off+=unit
        assert off==PAGE
        return calls,total,n,clock()-start

class FrontLane(Early):
    def __init__(self,d,host,dev,source):
        super().__init__(d,host,0,source)
    def kick(self,i):
        # Mapped slots deliberately start after the physical slab.
        if not 2<=i<=37 or self.running or len(self.host.data)<self.wide:return
        key0=i*4096+self.d*4096//torch.cuda.device_count()
        if any(k in self.host.index or k in self.dev.index for k in range(key0,key0+self.wide)):return
        slab=self.host.data
        off=len(slab)-self.wide
        def read_chunk(start):
            count=min(self.wide-start,64)
            keys=list(range(key0%4096+start,key0%4096+start+count))
            return self.early.read(i,slab.data_ptr()+(off+start)*PAGE,None,0,keys,[-1]*count,[-1]*count,None)
        self.running=(i,key0,slab,[self.producer.submit(read_chunk,j) for j in range(0,self.wide,64)])
    def plan(self,rows,H,E):
        prev=self.stats['ram_peak_bytes']
        for job in super().plan(rows,H,E):
            self.stats['ram_peak_bytes']=max(prev,min(self.stats['ram_peak_bytes'],len(self.host.data)*PAGE))
            used=[k for k in job[0] if k in self.mapped and k in self.host.index]
            self.stats['map_hits']+=len(used)
            self.used.update(k for k in job[0] if k in self.pre_gpu and k in self.dev.index)
            yield job
