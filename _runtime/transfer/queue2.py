"""Separate disk reads from resident copies. More CPU slots than device slots.
Each pinned slot is recycled only after its DMA event. Each GPU slot has an
independent event, recorded after the last user of every group has returned.
"""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as clock
from front import Front,FrontLane
from scheduler import remaining,GiB
from overlap import PAGE
import torch

recipe={}

class Resident(Front):
    reserved_heads=448
    def bind(self,lane):
        if len(self.keys[lane.d])+448//self.device_count>len(lane.host.data):
            raise RuntimeError('insufficient tail for lookahead')
        super().bind(lane)

class QueuedLane(FrontLane):
    def __init__(self,d,host,dev,src):
        super().__init__(d,host,dev,src)
        self.nd=torch.cuda.device_count()
        self.transfer_depth=self.depth
        self.copy_pool=ThreadPoolExecutor(2)
        self.slots=list(self.hostbuf.unbind())
        self.recipe=p=recipe.copy()
        if p.get('slim'):
            with torch.cuda.device(self.device):
                n=p['lead']+p['banks']
                assert n<=self.depth
                self.devbuf=None
                torch.cuda.empty_cache()
                if p.get('vector'):
                    from planes import SIZE
                    self.deviceplanes=torch.empty(n,SIZE,device=self.device,dtype=torch.uint8)
                    self.devbuf=self.deviceplanes[:,:32*PAGE].view(n,32,PAGE)
                    self.length_by_addr={}
                else:self.devbuf=torch.empty(n,32,PAGE,device=self.device,dtype=torch.uint8)
                self.stream.wait_stream(torch.cuda.current_stream(self.device))
                self.done=[None]*n
                self.transfer_depth=n
        self.staged=None
        target=(12+p['extra']//32) if p.get('direct') else (40 if self.nd==1 else 22)
        if remaining()>13*GiB:
            if p.get('direct'):
                assert self.depth==12 and p['extra']%32==0 and 320<=p['extra']<=800
                # Together with the 224-prefix the full allocation is capped at 1024 rows.
                self.staged=torch.empty(p['extra']+224,PAGE,dtype=torch.uint8,pin_memory=True)
                ext=self.staged[:p['extra']].view(-1,32,PAGE)
            else:ext=torch.empty(target-self.depth,32,PAGE,dtype=torch.uint8,pin_memory=True)
            self.slots.extend(ext.unbind())
            self.sent.extend([None]*(target-self.depth))
            self.depth=target
        if self.depth<target:raise MemoryError('host and WDDM headroom for bounded asynchronous transfer queue')
        self.stats['pinned_bytes']=sum(x.numel() for x in self.slots)+(224*PAGE if self.staged is not None else 0)
        if p.get('vector'):self.stats['pinned_bytes']+=self.hostplanes.nbytes+4096-self.hostbuf.nbytes
        # Stats is a Counter. Capacity is a gauge and must not be added to
        # the inherited slot count.
        self.stats['queue_depth']=len(self.slots)
        self.stats['dma_depth']=self.transfer_depth
        self.stats['qd']=5
        self.stats['capacity_gauges']=1
        self.readers.shape=(5,8)
    def kick(self,i):
        if self.running or not 2<=i<=37:return
        self.wide=(448 if 13<=i<=34 else 256)//self.nd
        super().kick(i)
    def enqueue(self):
        job=next(self.jobs,None)
        if job is None:return
        keys,origin,save,hits,put=job
        slot=self.step%self.depth
        self.step+=1
        fut=None
        cold=-1 in origin
        if len(hits)<len(keys):
            pool=self.pool if cold else self.copy_pool
            fut=pool.submit(self.readers.read,self.layer,self.slots[slot].data_ptr(),
                self.host.data.data_ptr(),len(self.host.data),[k%4096 for k in keys],origin,save,self.sent[slot])
        self.work.append((slot,keys,hits,put,fut,(self.step-1)%self.transfer_depth,cold))

    def batches(self,groups):
        j=0
        last=(self.d+1)*16//self.nd-1
        if groups and groups[0][0]%4096//256==last:
            # All staging reads from this layer's lookahead have completed at
            # this point. This final head has no overlap with those keys.
            assert not any(k in self.prefetched for group in groups for k in group)
            self.kick(self.layer+1)
        while j<len(groups):
            slot,keys,hits,put,fut,devslot,cold=self.work.popleft()
            assert keys==sum(groups[j:j+4],[])
            if fut:
                self.stats['jobs']+=1
                if fut.done():self.stats['already_ready']+=1
                start=clock()
                calls,total,miss,busy=fut.result()
                elapsed=clock()-start
                self.stats['wait_worker_s']+=elapsed
                self.stats['wait_disk_s' if cold else 'wait_copy_s']+=elapsed
                self.stats['ReadFile']+=calls;self.stats['returned_bytes']+=total
                self.stats['disk_pages']+=miss;self.stats['payload_bytes']+=miss*PAGE
                self.stats['read_and_pack_s']+=busy
            dst=self.devbuf[devslot,:len(keys)]
            buf=self.slots[slot]
            with torch.cuda.stream(self.stream):
                if self.done[devslot] is not None:self.stream.wait_event(self.done[devslot])
                cursor=0
                for pos,idx,n in self.runs(hits):
                    if cursor<pos:dst[cursor:pos].copy_(buf[cursor:pos],non_blocking=True)
                    dst[pos:pos+n].copy_(self.dev.data[idx:idx+n])
                    cursor=pos+n
                if cursor<len(keys):dst[cursor:].copy_(buf[cursor:len(keys)],non_blocking=True)
                self.sent[slot]=self.stream.record_event()
                for pos,idx,n in self.runs(put):
                    self.dev.data[idx:idx+n].copy_(dst[pos:pos+n])
                ready=self.stream.record_event()
            self.stats['h2d_bytes']+=PAGE*(len(keys)-len(hits))
            torch.cuda.current_stream(self.device).wait_event(ready)
            self.enqueue()
            for k in range(0,len(keys),8):
                yield groups[j],dst[k:k+8]
                j+=1
            self.done[devslot]=torch.cuda.current_stream(self.device).record_event()
    def finish(self):
        super().finish()
        if 2<=self.layer<=37:
            for k in ('wait_disk_s','wait_copy_s'):
                self.trace[-1][k]=self.stats[k]-self.prev[k]
    def close(self):
        self.copy_pool.shutdown()
        super().close()
