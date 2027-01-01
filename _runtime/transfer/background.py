"""Hide the cost of verifying the exact original routing tensors.
The synchronous baseline hashes two pinned buffers after both GPUs have drained.
The asynchronous path waits on a D2H completion event per lane, then joins the
checksum before that buffer may be reused. Nothing about routing is changed.
"""
import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as clock
import torch
from meter import Probe

def digest(ready,counts,buf):
    t=clock()
    ready.synchronize()
    start=clock()
    state=hashlib.sha256(counts)
    state.update(memoryview(buf.numpy()))
    return state.hexdigest(),start-t,clock()-start,len(counts)+buf.nbytes

class Background(Probe):
    def __init__(self,lane,trace):
        super().__init__(lane,trace)
        self.job=None
        self.verify_pool=ThreadPoolExecutor(1,thread_name_prefix='routecheck'+str(lane.d))
    def route(self,rows):
        assert self.job is None
        super().route(rows)
        ready=torch.cuda.current_stream(self.lane.device).record_event()
        self.job=self.verify_pool.submit(digest,ready,self.counts,self.buf)
    def finish(self):
        assert self.active and self.job is not None
        stamps=defaultdict(list)
        for kind,e in self.events:
            stamps[kind].append(self.log.us(self.offset)+round(self.anchor.elapsed_time(e)*1000))
        t=clock()
        value,prior,dt,n=self.job.result()
        self.info.update(check_wait_s=clock()-t,check_d2h_wait_s=prior,check_cpu_s=dt,check_bytes=n)
        self.log.layers.append(dict(step=self.lane.rounds,layer=self.lane.layer,lane=self.lane.d,
                anchor=self.log.us(self.offset),bracket_us=round((self.right-self.left)*1e6),
                routes=value,host=self.host,events=stamps,info=self.info))
        self.job=None
        self.events=[]
        self.active=False
    def close(self):
        self.verify_pool.shutdown()
        self.buf=None
