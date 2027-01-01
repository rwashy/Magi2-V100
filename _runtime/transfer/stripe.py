"""Real-weight path: exact current-layer routing, read ahead in bounded physical batches."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from time import perf_counter
from scheduler import ScheduledLane
from reader import Readers
from pager import PAGE
import torch

class QueuedLane(ScheduledLane):
    def __init__(self,d,host,dev,source):
        assert source.real
        super().__init__(d,host,dev,source)
        self.pool.shutdown()
        single=torch.cuda.device_count()==1
        self.depth=16 if single else 12
        workers=3 if single else 2
        self.pool=ThreadPoolExecutor(max_workers=workers)
        self.readers=Readers(source)
        from queue2 import recipe
        if recipe.get("vector"):
            from planes import SIZE
            buf=torch.empty(self.depth*SIZE+4096,dtype=torch.uint8,pin_memory=True)
            shift=(-buf.data_ptr())&4095
            self.hostplanes=buf[shift:shift+self.depth*SIZE].view(self.depth,SIZE)
            self.hostbuf=self.hostplanes[:,:32*PAGE].view(self.depth,32,PAGE)
            assert self.hostplanes.data_ptr()%4096==0
            self.devbuf=None
        else:
            self.hostbuf=torch.empty(self.depth,32,PAGE,dtype=torch.uint8,pin_memory=True)
            self.devbuf=torch.empty_like(self.hostbuf,device=self.device)
        self.done=[None]*self.depth
        self.sent=[None]*self.depth
        self.work=deque()
        self.stats.update(queue_depth=self.depth,readers=workers)
        self.rounds=0
        self.trace=[]
    def enter(self,i):
        assert not self.work
        self.layer=i
        self.prev=self.stats.copy()
        self.route_s=0
        if i==0:self.rounds+=1
    def finish(self):
        assert not self.work
        if 2<=self.layer<=37:
            keys=('gpu_hits','ram_hits','requests','disk_pages','returned_bytes','h2d_bytes','ReadFile','jobs',
                  'already_ready','wait_worker_s','read_and_pack_s','count_transfers')
            self.trace.append(dict(step=self.rounds,layer=self.layer,route_s=self.route_s,
                 **{k:self.stats[k]-self.prev[k] for k in keys}))
    def remember(self,*args):pass
    def close(self):
        super().close()
        self.readers.close()

    def plan(self,rows,H,E):
        # Each routing head has a distinct bank. Fill a cumulative quota only
        # once per layer on the first step. Never infer routing from the cache.
        before=self.layer*4096+self.d*H*E
        assert E==256 and 2<=self.layer<=37
        gpu=self.dev.index;ram=self.host.index
        heads=[]
        for h,_,_,_,counts in rows:
            ids=[before+h*E+j for j,n in enumerate(counts) if n]
            score=sum(min(n,8) for n in counts)
            heads.append((score,ids))
        additions={}
        if self.rounds==1:
            stop_g=len(self.dev.data)*(self.layer-1)//36
            stop_r=len(self.host.data)*(self.layer-1)//36
            for score,keys in sorted(heads,key=lambda z:-z[0]):
                for k in keys:
                    if len(gpu)<stop_g:
                        additions[k]=('g',len(gpu));gpu[k]=len(gpu)
                    elif len(ram)<stop_r:
                        additions[k]=('r',len(ram));ram[k]=len(ram)
                    else:break
        elif len(gpu)+len(ram):
            # Split resident heads across the compute schedule. Reduction and
            # final head locations are unchanged. Keep cold heads in disk order.
            hot=[];cold=[]
            for row,head in zip(rows,heads):
                ks=head[1]
                hits=sum(k in ram or k in gpu for k in ks)
                (hot if 2*hits>len(ks) else cold).append((row,head))
            if hot and cold:
                schedule=[]
                for i in range(H):
                    take_hot=(i+1)*len(hot)//H>i*len(hot)//H
                    schedule.append(hot[(i+1)*len(hot)//H-1] if take_hot else cold[i-i*len(hot)//H])
                rows[:]=[x[0] for x in schedule]
                heads[:]=[x[1] for x in schedule]
                assert sorted(x[0] for x in rows)==list(range(H))
        self.stats['ram_peak_bytes']=max(self.stats['ram_peak_bytes'],len(ram)*PAGE)
        self.stats['gpu_peak_bytes']=max(self.stats['gpu_peak_bytes'],len(gpu)*PAGE)
        for _,keys in heads:
            for j in range(0,len(keys),32):
                part=keys[j:j+32]
                origin=[];save=[];hits=[];put=[]
                for pos,k in enumerate(part):
                    idx=-1;dst=-1
                    if k in additions:
                        kind,n=additions[k]
                        if kind=='g':put.append((pos,n))
                        else:dst=n
                    elif k in gpu:
                        hits.append((pos,gpu[k]));idx=-2
                    elif k in ram:
                        idx=ram[k];self.stats['ram_hits']+=1
                    origin.append(idx);save.append(dst)
                self.stats['gpu_hits']+=len(hits)
                self.stats['requests']+=len(part)
                yield part,origin,save,hits,put

    def enqueue(self):
        job=next(self.jobs,None)
        if job is None:return
        keys,origin,save,hits,put=job
        slot=self.step%self.depth
        self.step+=1
        fut=None
        if len(hits)<len(keys):
            fut=self.pool.submit(self.readers.read,self.layer,self.hostbuf[slot].data_ptr(),
                self.host.data.data_ptr(),len(self.host.data),[k%4096 for k in keys],origin,save,self.sent[slot])
        self.work.append((slot,keys,hits,put,fut))

    def routes(self,x,gate,bias):
        start=perf_counter()
        rows=list(super().routes(x,gate,bias))
        self.route_s=perf_counter()-start
        self.jobs=self.plan(rows,*gate.shape[:2])
        for _ in range(self.depth):self.enqueue()
        yield from rows
        assert not self.work

    @staticmethod
    def runs(items):
        j=0
        while j<len(items):
            a,b=items[j];k=j+1
            while k<len(items) and items[k]==(a+k-j,b+k-j):k+=1
            yield a,b,k-j
            j=k

    def batches(self,groups):
        j=0
        while j<len(groups):
            slot,keys,hits,put,fut=self.work.popleft()
            assert keys==sum(groups[j:j+4],[])
            if fut:
                self.stats['jobs']+=1
                if fut.done():self.stats['already_ready']+=1
                start=perf_counter()
                calls,total,miss,busy=fut.result()
                self.stats['wait_worker_s']+=perf_counter()-start
                self.stats['ReadFile']+=calls;self.stats['returned_bytes']+=total
                self.stats['disk_pages']+=miss;self.stats['payload_bytes']+=miss*PAGE
                self.stats['read_and_pack_s']+=busy
            dst=self.devbuf[slot,:len(keys)]
            with torch.cuda.stream(self.stream):
                if self.done[slot] is not None:self.stream.wait_event(self.done[slot])
                cursor=0
                for pos,idx,n in self.runs(hits):
                    if cursor<pos:dst[cursor:pos].copy_(self.hostbuf[slot,cursor:pos],non_blocking=True)
                    dst[pos:pos+n].copy_(self.dev.data[idx:idx+n])
                    cursor=pos+n
                if cursor<len(keys):dst[cursor:].copy_(self.hostbuf[slot,cursor:len(keys)],non_blocking=True)
                self.sent[slot]=self.stream.record_event()
                for pos,idx,n in self.runs(put):
                    self.dev.data[idx:idx+n].copy_(dst[pos:pos+n])
                ready=self.stream.record_event()
            self.stats['h2d_bytes']+=PAGE*(len(keys)-len(hits))
            torch.cuda.current_stream(self.device).wait_event(ready)
            # The slot's old CPU buffer can be recycled once DMA has finished.
            self.enqueue()
            for k in range(0,len(keys),8):
                yield groups[j],dst[k:k+8]
                j+=1
            self.done[slot]=torch.cuda.current_stream(self.device).record_event()
