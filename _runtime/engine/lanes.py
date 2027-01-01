"""Exclusive row ownership, exact 256-row GEMMs and one graph per device."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import torch
import torch.nn.functional as F

from geometry import FFTAIL as TAIL,TEXT,N,VIDEO,AUDIO,CUT,TILE,FF,FFCAP,FFMIN,FFINIT
UNIT=256

DIM=6144
G=2**30
assert TILE%UNIT==0 and FFCAP*TILE<FF
def stamp():
    t=torch.cuda.Event(enable_timing=True)
    t.record()
    return t

class Replay:
    def __init__(self,s,d):
        self.s=s
        self.d=d
        self.stream=torch.cuda.Stream(device=d)
        with torch.cuda.device(d),torch.cuda.stream(self.stream):
            make=lambda *shape:torch.zeros(*shape,device=d,dtype=torch.float16)
            self.x=make(TILE,DIM)
            self.y=torch.empty_like(self.x)
            self.w=[make(4096,DIM),make(DIM,2048),make(4096,DIM),make(DIM,2048)]
            self.a=[make(32,DIM),make(4096,32),make(32,2048),make(DIM,32)]
            for _ in range(2):self.body()
            self.stream.synchronize()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=self.stream,capture_error_mode='thread_local'):
                self.body()
            self.graph.replay()
            self.stream.synchronize()
    def compile_boundary(self,count):
        assert 0<count<TILE and count%UNIT==0
        with torch.cuda.device(self.d),torch.cuda.stream(self.stream):
            self.body(count)
            self.stream.synchronize()
            self.partial=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.partial,stream=self.stream,capture_error_mode='thread_local'):
                self.body(count)
            self.partial.replay()
            self.stream.synchronize()
        self.partial_rows=count
    def body(self,rows=TILE):
        from fused_ops import current
        if current and 'ffn' in current.enabled:
            return current.ffn(self,rows)
        rot=self.s.rotate
        gate,down,mg,md=self.w
        a,b,c,d=self.a
        for x,dst in zip(self.x[:rows].split(UNIT),self.y[:rows].split(UNIT)):
            # The modality and shared projections originally rotate identical inputs twice.
            rx=rot(x)
            pair=F.linear(rx,gate)
            pair.add_(F.linear(F.linear(x,a),b))
            z=self.s.swiglu7(pair,fast=False)
            torch.mm(rot(z),down.T,out=dst)
            dst.add_(F.linear(F.linear(z,c),d))
            z=self.s.swiglu7(F.linear(rx,mg),fast=False)
            dst.add_(torch.mm(rot(z),md.T))
    def adapter(self,module):
        l=module.shared_gate_up_proj.v3
        r=module.shared_down_proj.v3
        assert l.scale==r.scale==1.0
        for dest,source in zip(self.a,(l.a,l.b,r.a,r.b)):
            assert dest.shape==source.shape and dest.dtype==source.dtype
            dest.copy_(source,non_blocking=True)
    def load(self,module):
        layers=[module.shared_gate_up_proj,module.shared_down_proj,module.modality_gate_up_proj,module.modality_down_proj]
        for dest,p in zip(self.w,layers):
            assert p.matrix.rotated and p.matrix.fmt=='convrot_w4a4'
            val=p.weight_for(0,dest.device)
            assert val.shape==dest.shape and val.dtype==dest.dtype
            dest.copy_(val)
            del val
    def run(self,buf):
        assert not len(buf)%UNIT and buf.is_contiguous() and buf.device.index==self.d
        for part in buf.split(TILE):
            self.x[:len(part)].copy_(part)
            if len(part)==TILE:self.graph.replay()
            elif getattr(self,'partial_rows',None)==len(part) and self.boundary_active:self.partial.replay()
            else:self.body(len(part))
            part.copy_(self.y[:len(part)])
    def other(self,module,x,opts):
        # Keep every original modality boundary, including the partial last chunk.
        assert x.shape==(TAIL,DIM)
        gate,down=module.shared_gate_up_proj,module.shared_down_proj
        result=torch.empty_like(x)
        for src,dst in zip(x.split(UNIT),result.split(UNIT)):
            left=gate.v3.add(F.linear(self.s.rotate(src),self.w[0]),src)
            h=self.s.swiglu7(left,fast=opts.fast_grouped_mm)
            down.v3.add(torch.mm(self.s.rotate(h),self.w[1].T,out=dst),h)
        self.s._ffn(x,module.modality_gate_up_proj,module.modality_down_proj,[VIDEO-FF,AUDIO,TEXT],
                    opts,add_to=result,rotated=False)
        x.copy_(result)

class Balanced:
    def __init__(self,s,trace):
        self.s=s
        self.trace=trace
        self.devices=[Replay(s,d) for d in (0,1)]
        self.decoupled=False
        self.flex=False
        self.capacity=FFCAP
        self.buffer=torch.empty(self.capacity*TILE,DIM,device=1,dtype=torch.float16)
        self.pool=ThreadPoolExecutor(2,thread_name_prefix='token_ffn')
        self.jobs=[None,None]
        self.args=None
        self.target=FFINIT
        self.adapt=trace.plan['profile'] in ('tuned','lean','bridge')
        self.history={}
        if self.adapt:self.target=FFINIT
        self.average=None
        self.results=trace.other['distribution']=[]
        self.released=None
        torch.cuda.set_device(0)
    def normalize(self,layer,x,ctx,opts,ev,i,ready=False):
        assert list(ctx.sizes)==[VIDEO,AUDIO,TEXT] and x.device.index==1
        assert self.args is None and self.jobs==[None,None]
        assert 2<=i<=37 and opts.token_chunk==UNIT
        t=ev.stamp()
        if not ready:
            layer.pre_norm.to(device=x.device)
            self.s._norm_modality_inplace(layer.pre_norm,x,ctx.sizes,UNIT)
        else:assert self.decoupled or len(x)>=TILE
        now=ev.add('mlp_norm',t)
        if not self.flex and self.adapt and i in self.history:
            self.target=round(.7*self.history[i]+.3*self.target)
        if not self.decoupled:self.target=min(self.target,len(x)//TILE)
        if getattr(self.trace,'pipe',None) and self.trace.pipe.mode=='C':
            self.target=max(self.target,FFINIT+1)
        self.target=min(self.capacity,self.target,len(x)//TILE if not self.decoupled else self.capacity)
        self.n=n=getattr(self,'joint_rows',None) or self.target*TILE
        assert n%UNIT==0 and 0<n<FF and n<=self.capacity*TILE
        if self.released is not None:torch.cuda.current_stream(1).wait_event(self.released)
        self.local_start=min(len(x),n)
        self.overflow=n-self.local_start
        self.done=None
        if self.overflow:assert self.decoupled and self.local_start==CUT
        self.buffer[:self.local_start].copy_(x[:self.local_start])
        self.devices[1].adapter(layer)
        ev.add('helper_preserve',now)
        self.record=dict(i=i,helper_rows=n,main_rows=N-n,tiles=self.target,
                        reserve_B=self.buffer.nbytes,avoided_roundtrip_B=2*self.local_start*DIM*2,spill_rows=self.overflow,spill_B=self.overflow*DIM*4,
                        lora_copy_B=sum(z.nbytes for z in self.devices[1].a))
    def prepare(self,s,layer,x,ctx,opts,ev,start):
        assert self.args is None and s is self.s
        self.args=layer,x,opts,start
        if self.overflow:
            # Split has finished reading the normalized rows. Return into precisely
            # this range. No routed expert or main FFN worker reads it again.
            self.span=slice(self.local_start,self.n)
            self.sendbuf=self.buffer[self.span].view(-1,48,128)
            self.mainbuf=x[self.span].view(-1,48,128)
            self.incoming=self.trace.pipe.link[0].transfer([(self.mainbuf,self.sendbuf)],start,start)
    def submit(self,d):
        assert self.jobs[d] is None and self.args is not None
        self.jobs[d]=self.pool.submit(self.worker,d,*self.args)
    @torch.inference_mode()
    def worker(self,d,layer,x,opts,start):
        dev=self.devices[d]
        with torch.cuda.device(d),torch.cuda.stream(dev.stream):
            dev.stream.wait_event(start)
            t0=stamp()
            if not d:
                dev.adapter(layer)
                x.record_stream(dev.stream)
            dev.load(layer)
            t1=stamp()
            if d:dev.run(self.buffer[:self.n])
            else:dev.run(x[self.n:FF])
            t2=stamp()
            if not d:dev.other(layer,x[FF:],opts)
            return t0,t1,t2,stamp()
    def collect(self,ev,when):
        self.stamps=[job.result() for job in self.jobs]
        self.jobs=[None,None]
        layer,x,opts,_=self.args
        self.args=None
        # Video graph calls execute both LoRA products per 256-row tile.
        # The ordinary Delta.add calls for the final non-video rows record real probes.
        for mod in (layer.shared_gate_up_proj,layer.shared_down_proj):
            previous=mod.v3.bindings-1
            assert 0<=previous<6
            assert mod.v3.rows==previous*N+TAIL and mod.v3.calls==previous*(FF//UNIT+(TAIL+255)//256)+(TAIL+255)//256
            mod.v3.calls+=FF//UNIT
            mod.v3.rows+=FF
        torch.cuda.current_stream(0).wait_event(self.stamps[0][-1])
        if self.overflow:
            assert self.done is not None
            torch.cuda.current_stream(0).wait_event(self.done)
            del self.mainbuf,self.sendbuf
        return x,ev.add('ffn_join',when)
    def remote_add(self,out,ev):
        with torch.cuda.device(1):
            t=stamp()
            torch.cuda.current_stream(1).wait_event(self.stamps[1][-1])
            st=ev.add('remote_join',t)
            out[:self.local_start].add_(self.buffer[:self.local_start])
            self.released=ev.add('remote_add',st)
    def feedback(self,eng,ev):
        # Called only after the model's existing layer fence. Use completion
        # times, not CPU job return times, in a common anchored time domain.
        fins=[]
        record=self.record
        lanes=self.trace.layers[-2:]
        assert [x['lane'] for x in lanes]==[0,1]
        for d,(a,b,c,f) in enumerate(self.stamps):
            p=eng.lanes[d].probe
            us=lambda x:self.trace.us(p.offset)+round(p.anchor.elapsed_time(x)*1000)
            stop=lanes[d]['events']['d'][-1]
            record['lane'+str(d)]=dict(begin=us(a),ready=us(b),body_end=us(c),end=us(f),expert_end=stop,
                    weights_s=a.elapsed_time(b)/1000,video_s=b.elapsed_time(c)/1000,tail_s=c.elapsed_time(f)/1000)
            fins.append(max(stop,us(f)))
        skew=(lanes[0]['events']['d'][-1]-lanes[1]['events']['d'][-1])/1000.
        end=(fins[0]-fins[1])/1000.
        # The remote add can exploit the primary merge and cross-device return.
        # Avoid pushing more work to the helper when its actual join blocks.
        lag=ev.spans['remote_join'][0].elapsed_time(ev.spans['remote_join'][1])
        pressure=.85*skew+.15*end-2.*lag
        self.average=pressure if self.average is None else .55*self.average+.45*pressure
        advance=0 if abs(self.average)<8 else min(3,max(1,round(abs(self.average)/18)))
        if self.average<0:advance=-advance
        self.target=min(self.capacity,max(max(1,FFINIT*5//11),self.target+advance))
        if self.flex:
            # Estimate the number of tiles needed to remove the measured tail.
            # Limit outliers due to isolated DMA delays and a slow remote add.
            err=max(-110,min(110,end-1.5*lag))
            self.filtered=.60*self.filtered+.40*err
            delta=0 if abs(self.filtered)<12 else min(2,max(1,round(abs(self.filtered)/35)))
            self.target=max(FFMIN,min(self.capacity,record['tiles']+(delta if self.filtered>0 else -delta)))
            if self.target!=record['tiles']:self.filtered*=.60
            record['filtered_ms']=self.filtered
        elif self.adapt:
            # Bounded correction. The signed completion difference includes
            # the remote input copy and the shared work assigned this round.
            clipped=max(-45,min(45,pressure))
            self.history[record['i']]=min(self.capacity,max(max(1,FFINIT*5//11),record['tiles']+clipped/25))
            self.target=round(.55*self.history[record['i']]+.45*(FFINIT+.6))
        record.update(primary_minus_helper_ms=skew,finish_delta_ms=end,join_ms=lag,feedback_ms=self.average,next_tiles=self.target)
        self.results.append(record)
    def close(self):
        self.pool.shutdown()
