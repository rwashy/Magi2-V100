"""Two independent half-head transfers and overlapped shared FFNs. No P2P requirement."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import torch
from geometry import N
from twins import Flash,stamp

class HalfPipe(Flash):
    def __init__(self,core):
        super().__init__(core,32)
        self.aux=[torch.cuda.Stream(device=d) for d in (0,1)]
        self.windows=[]
    @contextmanager
    def side(self,wait):
        a,b=self.aux
        with torch.cuda.stream(b),torch.cuda.stream(a):
            assert torch.cuda.current_stream(0)==a and torch.cuda.current_stream(1)==b
            for stream in (a,b):stream.wait_event(wait)
            yield
    def __call__(self,q,k,v,sinks,valid,**kw):
        assert valid==len(q)==N and q.shape==(valid,64,128) and k.shape==v.shape==(valid,8,128)
        assert kw.get('reuse_query') and q.is_contiguous() and q.device.index==0
        cur=[torch.cuda.current_stream(d) for d in (0,1)]
        def send(h):
            src=(q[:,h:h+16],k[:,h//8:h//8+2],v[:,h//8:h//8+2],sinks[h:h+16])
            self.forward+=sum(z.nbytes for z in src)
            return tuple(z.contiguous().to('cuda:1',non_blocking=True) for z in src)
        def helper(args):
            with torch.cuda.device(1):
                out=torch.empty_like(args[0])
                self.fn.group(*args,out)
                return out
        def local(h):
            self.fn.group(q[:,h:h+16],k[:,h//8:h//8+2],v[:,h//8:h//8+2],sinks[h:h+16],q[:,h:h+16])
        t0=stamp()
        batch=send(32)
        t1=stamp()
        with torch.cuda.device(1):
            b0=stamp()
            one=helper(batch)
            first=stamp()
        local(0)
        # Q columns are disjoint. This stream cannot read them until the
        # original QKV producer is done. Caller retains all source tensors.
        with self.side(t1):
            s0=stamp()
            more=send(48)
            s1=stamp()
            with torch.cuda.device(1):ready=stamp()
        with torch.cuda.device(1):
            cur[1].wait_event(ready)
            for x in more:x.record_stream(cur[1])
            two=helper(more)
            b1=stamp()
        local(16)
        t2=stamp()
        # First 16 remote heads can return before the last 16 finish.
        with self.side(first):
            one.record_stream(self.aux[1])
            r0=stamp()
            q[:,32:48].copy_(one.to('cuda:0',non_blocking=True))
            r1=stamp()
        q[:,48:].copy_(two.to('cuda:0',non_blocking=True))
        cur[0].wait_event(r1)
        t3=stamp()
        self.reverse+=one.nbytes+two.nbytes
        self.units.append((t0,t1,t2,t3,b0,b1))
        self.windows.append((s0,s1,r0,r1))
        return q
    def summary(self):
        r=super().summary()
        r.update(core_times=self.fn.times(),method=self.fn.method,
                 side_seconds=[[a.elapsed_time(b)/1000,c.elapsed_time(d)/1000] for a,b,c,d in self.windows])
        return r

def feed(s,layer,x,ctx,opts,ev,start):
    shared=s._ffn(x,layer.shared_gate_up_proj,layer.shared_down_proj,[len(x)],opts,rotated=False)
    start=ev.add('shared',start)
    s._ffn(x,layer.modality_gate_up_proj,layer.modality_down_proj,ctx.sizes,opts,add_to=shared,rotated=False)
    end=ev.add('modality',start)
    return shared,end

class Concurrent:
    def __init__(self):
        self.stream=torch.cuda.Stream(device=0)
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='unrouted')
        self.args=self.job=None
    def prepare(self,*args):
        assert self.args is self.job is None
        self.args=args
    def submit(self):
        assert self.job is None and self.args
        self.job=self.pool.submit(self.ffn,*self.args)
    @torch.inference_mode()
    def ffn(self,s,layer,x,ctx,opts,ev,start):
        with torch.cuda.device(0),torch.cuda.stream(self.stream):
            self.stream.wait_event(start)
            x.record_stream(self.stream)
            return feed(s,layer,x,ctx,opts,ev,ev.stamp())
    def collect(self,ev,when):
        shared,done=self.job.result()
        self.args=self.job=None
        main=torch.cuda.current_stream(0)
        main.wait_event(done)
        shared.record_stream(main)
        return shared,ev.add('ffn_join',when)
    def close(self):
        self.pool.shutdown()
