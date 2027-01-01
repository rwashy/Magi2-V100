"""The independent queue2 path with timestamps around its existing waits, transfers and compute."""
from queue2 import QueuedLane
from meter import Probe,TimedReads,now
import torch
from time import perf_counter as clock
from overlap import PAGE

class EarlyFuture:
    def __init__(self,f,probe):
        self.f=f;self.probe=probe
    def result(self):
        a=now()
        val=self.f.result()
        self.probe.wait(a,now(),2)
        return val

class Metered(QueuedLane):
    def monitor(self,log):
        self.log=log
        self.probe=Probe(self,log)
        self.readers=TimedReads(self.readers,self.d,log,False)
        self.early=TimedReads(self.early,self.d,log,True)
    def kick(self,i):
        if not self.running:
            super().kick(i)
            if self.running:
                layer,k,slab,futs=self.running
                self.running=layer,k,slab,[EarlyFuture(f,self.probe) for f in futs]
    def plan(self,rows,H,E):
        self.probe.route(rows)
        yield from super().plan(rows,H,E)
    def finish(self):
        super().finish()
        if self.d==1:
            assert not self.log.markers
            self.log.markers.append((self.rounds,self.layer))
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
            self.probe.point('w')
            if fut:
                self.stats['jobs']+=1
                if fut.done():self.stats['already_ready']+=1
                start=clock()
                calls,total,miss,busy=fut.result()
                end=clock();elapsed=end-start
                self.probe.wait(start,end,cold)
                self.stats['wait_worker_s']+=elapsed
                self.stats['wait_disk_s' if cold else 'wait_copy_s']+=elapsed
                self.stats['ReadFile']+=calls;self.stats['returned_bytes']+=total
                self.stats['disk_pages']+=miss;self.stats['payload_bytes']+=miss*PAGE
                self.stats['read_and_pack_s']+=busy
            dst=self.devbuf[devslot,:len(keys)]
            buf=self.slots[slot]
            with torch.cuda.stream(self.stream):
                if self.done[devslot] is not None:self.stream.wait_event(self.done[devslot])
                self.probe.point('a',self.stream)
                cursor=0
                for pos,idx,n in self.runs(hits):
                    if cursor<pos:dst[cursor:pos].copy_(buf[cursor:pos],non_blocking=True)
                    dst[pos:pos+n].copy_(self.dev.data[idx:idx+n])
                    cursor=pos+n
                if cursor<len(keys):dst[cursor:].copy_(buf[cursor:len(keys)],non_blocking=True)
                self.sent[slot]=self.stream.record_event()
                self.probe.point('b',self.stream)
                for pos,idx,n in self.runs(put):
                    self.dev.data[idx:idx+n].copy_(dst[pos:pos+n])
                ready=self.stream.record_event()
            self.stats['h2d_bytes']+=PAGE*(len(keys)-len(hits))
            torch.cuda.current_stream(self.device).wait_event(ready)
            self.probe.point('r')
            self.enqueue()
            for k in range(0,len(keys),8):
                yield groups[j],dst[k:k+8]
                j+=1
            self.done[devslot]=torch.cuda.current_stream(self.device).record_event()
            self.probe.point('d')
