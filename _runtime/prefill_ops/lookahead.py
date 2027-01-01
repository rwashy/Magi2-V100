"""One bounded lookahead per lane; no predicted expert enters the router."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as clock
from overlap import Readers,PAGE
from resident import PreparedLane
import torch

class Early(PreparedLane):
    def __init__(self,d,host,dev,source):
        super().__init__(d,host,dev,source)
        self.wide=256//torch.cuda.device_count()
        self.producer=ThreadPoolExecutor(2)
        self.early=Readers(source,depth=5,mib=8)
        self.running=None
        self.prefetched={}
        self.io_total={}
        self.readers.shape=(5,8)

    def kick(self,i):
        if not 2<=i<=37 or self.running or len(self.host.data)<self.wide:return
        base=i*4096+self.d*4096//torch.cuda.device_count()
        # Select a contiguous physical region outside persistent CPU/GPU slots.
        key0=next((k for k in range(base,base+4096//torch.cuda.device_count(),256)
               if all(j not in self.host.index and j not in self.dev.index for j in range(k,k+self.wide))),None)
        if key0 is None:return
        slab=self.host.data
        off=len(slab)-self.wide
        assert all(x<off for x in self.host.index.values())
        def read_chunk(start):
            count=min(self.wide-start,64)
            addr=slab.data_ptr()+(off+start)*PAGE
            keys=[key0%4096+start+j for j in range(count)]
            return self.early.read(i,addr,None,0,keys,[-1]*count,[-1]*count,None)
        self.running=(i,key0,slab,[self.producer.submit(read_chunk,j) for j in range(0,self.wide,64)])

    def enter(self,i):
        super().enter(i)
        if 2<=i<=37:self.kick(i)

    def plan(self,rows,H,E):
        # The demands have already been computed exactly. Only their data source changes.
        if self.running:
            layer,key0,slab,futs=self.running
            assert layer==self.layer
            t=clock()
            for f in futs:
                calls,total,n,busy=f.result()
                self.stats['ReadFile']+=calls
                self.stats['returned_bytes']+=total
                self.stats['disk_pages']+=n
                self.stats['payload_bytes']+=n*PAGE
                self.stats['read_and_pack_s']+=busy
                self.stats['predicted']+=n
            self.stats['early_wait_s']+=clock()-t
            if slab is self.host.data:
                self.prefetched={key0+j:len(slab)-self.wide+j for j in range(self.wide)}
                self.host.index.update(self.prefetched)
            self.running=None
        for job in super().plan(rows,H,E):
            if self.prefetched:
                used=sum(k in self.prefetched for k in job[0])
                self.stats['predicted_used']+=used
                self.stats['ram_hits']-=used
            yield job

    def routes(self,*args):
        yield from super().routes(*args)
        for k in self.prefetched:
            self.host.index.pop(k)
            self.used.discard(k)
        self.prefetched.clear()
        self.kick(self.layer+1)

    def finish(self):
        super().finish()
        if 2<=self.layer<=37:
            for k in ('early_wait_s','predicted','predicted_used'):
                self.trace[-1][k]=self.stats[k]-self.prev[k]

    def close(self):
        self.producer.shutdown()
        more=self.early.stats()
        self.early.close()
        self.running=None
        super().close()
        total=Counter(self.io_total)
        total.update(more)
        total['max_depth']=max(self.io_total['max_depth'],more['max_depth'])
        self.io_total.update(total)
