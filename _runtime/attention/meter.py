"""Low-overhead CPU wait spans and paired CUDA event times. No per-job CUDA sync.
All timestamps stored as microseconds from one process perf_counter origin.
The GIL protects list appends. Only digests of the exact routes leave RAM.
"""
from time import perf_counter as now
from collections import defaultdict
from contextlib import contextmanager
import hashlib,struct
import torch

class Trace:
    def __init__(self):
        self.zero=now()
        self.read=[]
        self.layers=[]
        self.boundaries=[]
        self.joins=[]
        self.markers=[]
        self.other={}
        self.step=0
    def us(self,t):
        return round((t-self.zero)*1.e6)
    def finish(self):
        return dict(schema=1,unit='us',read=self.read,lanes=self.layers,joins=self.joins,
                    layer_sync=self.boundaries,other=self.other)

class TimedReads:
    def __init__(self,inner,index,trace,early):
        self.inner,self.index,self.trace,self.early=inner,index,trace,early
    def read(self,layer,ptr,host,cap,ids,orig,save,event):
        start=now()
        result=self.inner.read(layer,ptr,host,cap,ids,orig,save,event)
        end=now()
        # Fields: begin, end, lane, target layer, origin type, calls, bytes, disk pages.
        self.trace.read.append([self.trace.us(start),self.trace.us(end),self.index,layer,
                                2 if self.early else int(result[2]>0),*result[:3]])
        return result
    def stats(self):
        return self.inner.stats()
    def close(self):
        self.inner.close()

class Probe:
    def __init__(self,lane,trace):
        self.lane=lane
        self.log=trace
        self.pool=[]
        self.buf=None
        self.anchor=torch.cuda.Event(enable_timing=True)
        self.anchor.record(torch.cuda.current_stream(lane.device))
        self.anchor.synchronize()
        self.events=[]
        self.host=[]
        self.schema={}
        self.info={}
    def arm(self):
        self.n=0
        self.events=[]
        self.host=[]
        self.info={}
        self.schema={}
        self.counts=b''
        self.active=False
        self.left=now()
        self.anchor.record(torch.cuda.current_stream(self.lane.device))
        self.anchor.synchronize()
        self.right=now()
        self.offset=(self.left+self.right)*.5
    def route(self,rows):
        # Sorted stable permutation + bins reconstruct all original Top-8 IDs;
        # the exact FP32 probabilities are copied beside them in head order.
        self.counts=b''.join(struct.pack('<257i',r[0],*r[4]) for r in rows)
        n=sum(t.nbytes for r in rows for t in r[2:4])
        if self.buf is None or len(self.buf)!=n:
            self.buf=torch.empty(n,dtype=torch.uint8,pin_memory=True)
        p=0
        for r in rows:
            for x in r[2:4]:
                b=x.view(torch.uint8).reshape(-1)
                self.buf[p:p+b.numel()].copy_(b,non_blocking=True)
                p+=b.numel()
        assert p==n
        self.active=True
    def wait(self,a,b,cold):
        self.host.append([self.log.us(a),self.log.us(b),int(cold)])
    def point(self,kind,stream=None):
        if self.n==len(self.pool):
            self.pool.append(torch.cuda.Event(enable_timing=True))
        event=self.pool[self.n];self.n+=1
        event.record(stream if stream is not None else torch.cuda.current_stream(self.lane.device))
        self.events.append((kind,event))
        return event
    def finish(self):
        # Called only after the same inter-device synchronization as vanilla.
        assert self.active
        stamps=defaultdict(list)
        for kind,e in self.events:
            stamps[kind].append(self.log.us(self.offset)+round(self.anchor.elapsed_time(e)*1000))
        digest=hashlib.sha256(self.counts)
        digest.update(memoryview(self.buf.numpy()))
        self.log.layers.append(dict(step=self.lane.rounds,layer=self.lane.layer,lane=self.lane.d,
                anchor=self.log.us(self.offset),bracket_us=round((self.right-self.left)*1e6),
                routes=digest.hexdigest(),host=self.host,events=stamps,info=self.info))
        self.events=[]
        self.active=False

def install(e,trace,expert_fn):
    """Wrap exactly the existing split, P2P input, head reduction and output concatenation."""
    original=e.Engine
    common_sync=e.sync
    class Watch(original):
        @torch.inference_mode()
        def __call__(self,moe,x,opts,interrupt,**kw):
            if self.nd!=2:return super().__call__(moe,x,opts,interrupt,**kw)
            H,E=moe.num_heads,moe.num_experts
            assert H==16 and E==256 and moe.top_k==8 and moe.route_scale==5.16 and moe.d_head==512 and moe.d_expert==2048
            src=x.view(-1,H,512)
            r=moe.router.weight.view(H,E,512)
            b=moe.router.expert_bias.view(H,E)
            a=H//2
            # Each router already takes a contiguous copy of one head.
            # Borrow the split projection until the last reader has drained.
            parts=[(src[:,j:j+a],r[j:j+a],b[j:j+a]) for j in (0,a)]
            streamed=hasattr(e,'return_streams')
            local=getattr(trace,'pipe',None) and trace.pipe.mode in ('C','T','U','P','V','L','M','N','K')
            if local:
                assert not streamed
                peer=trace.concurrent.side_expert
                parts[1]=(peer.view(-1,H,512)[:,a:],r[a:],b[a:])
            if streamed:
                assert src.is_contiguous() and src.device.index==0
                # Per-head contiguous D2D copies on two non-default streams.
                # Keep their destination alive through the existing layer fence.
                e.incoming=src.new_empty(a,len(src),512)
            drain=now()
            torch.cuda.synchronize(x.device)
            if local:torch.cuda.synchronize(1)
            done=now()
            for lane in self.lanes:lane.probe.arm()
            ends=[None,None]
            starts=[None,None]
            def task(k):
                starts[k]=now()
                val=expert_fn(self.ops,self.lanes[k],*parts[k],k*a,self.i)
                ends[k]=now()
                return val
            submit=now()
            jobs=[self.pool.submit(task,k) for k in range(2)]
            try:
                outputs=[job.result() for job in jobs]
            except BaseException:
                for job in jobs:job.cancel()
                raise
            both=now()
            if streamed:
                # Explicit receiver fence, even when engine synchronization
                # only covers the two default streams.
                torch.cuda.current_stream(0).wait_stream(e.return_streams[0])
                torch.cuda.current_stream(0).wait_stream(e.return_streams[1])
            common_sync()
            drained=now()
            for lane in self.lanes:lane.probe.finish()
            logged=now()
            if not local:self.lanes[1].stats['peer_outputs']+=outputs[1].nbytes
            assert x.is_contiguous() and src.data_ptr()==x.data_ptr()
            if local:
                assert outputs[0].data_ptr()==src.data_ptr()
                assert outputs[1].data_ptr()==parts[1][0].data_ptr()
            elif streamed:
                assert outputs[0].data_ptr()==src.data_ptr()
                src[:,a:].copy_(e.incoming.transpose(0,1))
                del e.incoming
            else:
                if trace.plan['profile'] in ('lean','bridge'):assert outputs[0].data_ptr()==src.data_ptr()
                else:src[:,:a].copy_(outputs[0])
                src[:,a:].copy_(outputs[1].to(x.device))
            result=x
            gathered=now()
            trace.joins.append(dict(step=self.lanes[0].rounds,layer=self.i,
                    enter=trace.us(drain),pre_sync=trace.us(done),submit=trace.us(submit),
                    start=list(map(trace.us,starts)),finish=list(map(trace.us,ends)),both=trace.us(both),
                    drained=trace.us(drained),logged=trace.us(logged),gathered=trace.us(gathered)))
            if hasattr(trace,'priority'):trace.priority.after_join(self.lanes,self.i)
            return result
    def sync():
        t=now();common_sync()
        if trace.markers:
            step,layer=trace.markers.pop()
            trace.boundaries.append([step,layer,trace.us(t),trace.us(now())])
    e.Engine=Watch
    e.sync=sync
    def restore():
        e.Engine=original
        e.sync=common_sync
    return restore
