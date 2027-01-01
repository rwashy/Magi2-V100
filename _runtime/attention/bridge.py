"""Contiguous ownership of residual rows throughout a denoising interval."""
import torch
from torch.nn import functional as F
from rows import Kernels
from geometry import N,TEXT
from geometry import BASE as CUT,CUT as SPLIT,UPPER,VIDEO,AUDIO,FFINIT,TILE
BLOCK=2048
assert CUT%BLOCK==0
class VideoGraph:
    """Repeat the original eight 256-row FP32 GEMMs. Never combine the K reductions."""
    def __init__(self,d,k,ops):
        self.k=k;self.ops=ops
        self.stream=torch.cuda.Stream(device=d)
        with torch.cuda.device(d),torch.cuda.stream(self.stream):
            self.buf=torch.zeros(BLOCK,24576,device=d,dtype=torch.half)
            self.w=torch.zeros(24,24576,device=d)
            self.h=torch.empty(BLOCK,24,device=d)
            self.y=torch.empty(256,24576,device=d)
            self.body()
            self.stream.synchronize()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=self.stream,capture_error_mode='thread_local'):
                self.body()
            self.graph.replay()
            self.stream.synchronize()
    def body(self):
        for x,y in zip(self.buf.split(256),self.h.split(256)):
            inp=self.k.norm(x,self.y) if self.k.wide else self.ops.projector.op.norm(x)
            torch.mm(inp,self.w.T,out=y)
    def project(self,streams,weight,h):
        self.w.copy_(weight)
        width=len(streams)//BLOCK*BLOCK
        for j in range(0,width,BLOCK):
            self.buf.copy_(streams[j:j+BLOCK])
            self.graph.replay()
            h[j:j+BLOCK].copy_(self.h)
        return width

class Bridge:
    def __init__(self,s,ops,config,trace):
        self.s=s;self.ops=ops;self.cfg=config;self.trace=trace
        self.k=Kernels()
        self.checks=self.k.calibrate()
        self.graph=[VideoGraph(d,self.k,ops) for d in (0,1)]
        self.pending=[]
        self.marks=[]
        self.logs=trace.other['bridge']=[]
        trace.other['kernel_checks']=self.checks
        assert config['pre'] is not None and config['post'] is not None
    def start(self,hidden,step,ff):
        self.cut=CUT
        self.mode=self.trace.plan.get('series',self.trace.plan['layout']*6)[step-1]
        ff.flex=self.mode!='A'
        ff.decoupled=self.mode in 'DEFG'
        if ff.decoupled:
            self.cut=SPLIT
            assert len(hidden[1])==self.cut and len(hidden[0])==N-self.cut
        if self.trace.plan.get('series'):
            ff.history.clear()
            ff.average=None
            ff.target=FFINIT
        ff.filtered=0.
        self.cool=0
        self.moves=self.trace.other.setdefault('moves',[])
        self.trace.fusion.local=None
        if not ff.flex or ff.decoupled:return hidden
        # The current cut can grow, leaving a small inactive overlap. Only live
        # views are consumed by mHC and finite checks, never the reserved band.
        assert len(hidden[1])==UPPER
        return hidden
    def relocate(self,storage,i,ff):
        if self.mode in 'ADEFG':return storage
        old=self.cut
        new=old
        if i==40:
            new=CUT
        elif 2<=i<=37:
            need=(ff.target*TILE+BLOCK-1)//BLOCK*BLOCK
            self.cool=self.cool+1 if need<=old-4096 else 0
            if need>old:
                new=min(len(storage[1]),need+BLOCK)
                self.cool=0
            elif self.cool>=5:
                new=max(CUT,need+BLOCK)
                self.cool=0
        if new!=old:
            start=torch.cuda.Event(enable_timing=True)
            end=torch.cuda.Event(enable_timing=True)
            start.record()
            if new>old:storage[1][old:new].copy_(storage[0][old-CUT:new-CUT],non_blocking=True)
            else:storage[0][new-CUT:old-CUT].copy_(storage[1][new:old],non_blocking=True)
            end.record()
            self.marks.append((dict(step=self.trace.step,i=i,old=old,new=new,B=abs(new-old)*49152),start,end))
            self.cut=new
        return (storage[0][new-CUT:],storage[1][:new])
    def part(self,d,branch,ss,weight,bias,norm,ws):
        n=len(ss)
        sizes=[self.cut,0,0] if d else [VIDEO-self.cut,AUDIO,TEXT]
        assert ss.shape==(n,4,6144) and n==sum(sizes) and ss.device.index==d and ss.is_contiguous()
        h=ss.new_empty((n,24),dtype=torch.float)
        wide=ss.flatten(1)
        start=self.graph[d].project(wide[:sizes[0]],weight[:24],h)
        if not d:
            for sl,kind,counts in self.s.chunks([sizes[0]-start,AUDIO,TEXT],256):
                cut=slice(start+sl.start,start+sl.stop)
                h[cut]=branch.proj(self.ops.projector.rms(wide[cut],cut),counts)
        else:assert start==n
        h.add_(bias)
        a,b,c=h.split([4,4,16],dim=1)
        pre=a.sigmoid().half()
        post=(2*b.sigmoid()).half()
        logits=c.reshape(-1,4,4).contiguous()
        x=ss.new_empty((n,6144))
        self.ops.mix(ss,pre,x,order=self.cfg['pre'])
        res=torch.empty_like(logits,dtype=torch.half)
        for src,dst in zip(logits.split(16384),res.split(16384)):
            if self.k.mode>=0:self.k.balance(src,dst,self.k.mode)
            else:dst.copy_(branch.sinkhorn(src))
        if norm is not None:
            assert self.k.small and norm.eps==1.e-6
            off=0
            for m,length in enumerate(sizes):
                if length:
                    z=x[off:off+length]
                    self.k.norm(z,z,ws[m if len(ws)>1 else 0])
                    off+=length
        return post,res,x
    def begin(self,i,tag,branch,streams,mlp,ctx,opts,ev,concurrent):
        dist=tag=='mlp' and 2<=i<=37
        assert torch.cuda.current_device()==0
        marker=ev.stamp()
        norm=mlp.pre_norm if dist and self.k.small else None
        w=branch.proj.weight
        assert w.device.index==0 and w.dtype==torch.float32 and w.shape[1]==24576
        W=norm.weight.view(-1,6144) if norm is not None else None
        aux=(w[:24].to(1,non_blocking=True),branch.bias.to(1,non_blocking=True),
             W[:1].to(1,non_blocking=True) if W is not None else None)
        with torch.cuda.device(1):
            t=ev.stamp()
            second=self.part(1,branch,streams[1],aux[0],aux[1],norm,aux[2])
            a=ev.stamp()
        main=self.part(0,branch,streams[0],w,branch.bias,norm,W)
        b=ev.add(tag+'_mhc_pre',marker)
        if dist:
            if norm is not None:
                with torch.cuda.device(1):concurrent.normalize(mlp,second[2],ctx,opts,ev,i,ready=True)
            else:
                self.s._norm_modality_inplace(mlp.pre_norm,main[2],[VIDEO-self.cut,AUDIO,TEXT],256)
                with torch.cuda.device(1):
                    mlp.pre_norm.to(1)
                    self.s._norm_modality_inplace(mlp.pre_norm,second[2],[self.cut,0,0],256)
                with torch.cuda.device(1):concurrent.normalize(mlp,second[2],ctx,opts,ev,i,ready=True)
        # Assemble only the auxiliary prefix across devices. Retain all four wide residuals locally.
        twin=self.mode in 'CDEFG' and tag=='attention' and 2<=i<=37
        routed_local=dist and getattr(self.trace,'pipe',None) and self.trace.pipe.mode in ('C','T','U','P','V','L','M','N','K')
        if routed_local:
            assert concurrent.local_start<=self.cut
            concurrent.side_norm=second[2]
            x=main[2].new_empty(N,6144)
            x[self.cut:].copy_(main[2])
            t0=ev.stamp()
            backrows=slice(concurrent.local_start,self.cut)
            concurrent.record['return_rows']=self.cut-concurrent.local_start
            if concurrent.local_start<self.cut:
                x[backrows].copy_(second[2][backrows],non_blocking=True)
        elif twin:
            x=main[2]
            assert self.trace.fusion.local is None
            self.trace.fusion.local=second[2]
            t0=ev.stamp()
        else:
            x=main[2].new_empty(N,6144)
            x[self.cut:].copy_(main[2])
            t0=ev.stamp()
            x[:self.cut].copy_(second[2],non_blocking=True)
        if dist and hasattr(self.trace,'wire'):
            self.trace.wire.bridge(i,1,'MLP_in',second[2])
        t1=ev.add(tag+'_to_main',t0)
        self.pending.append((dict(step=self.trace.step,i=i,tag=tag,cut=self.cut,mode=self.mode,forward=0 if twin or routed_local else self.cut*6144*2,
                side_weight_bytes=sum(v.nbytes for v in aux if v is not None)),(t,a),(marker,b),(t0,t1)))
        return (main[0],second[0]),(main[1],second[1]),x
    def finish(self,tag,streams,post,res,out,ev,concurrent,dist):
        marker=ev.stamp()
        twin=self.trace.fusion.local is not None
        if dist and getattr(self.trace,'pipe',None) and self.trace.pipe.mode in ('C','T','U','P','V','L','M','N','K'):
            assert not twin and tag=='mlp' and len(out)==N-self.cut
            twin=True
            second=concurrent.side_output
            concurrent.side_output=None
        elif twin:
            assert tag=='attention' and len(out)==N-self.cut
            second=self.trace.fusion.local
            self.trace.fusion.local=None
        else:second=out[:self.cut].to(1,non_blocking=True)
        if tag=='mlp' and hasattr(self.trace,'wire'):
            self.trace.wire.bridge(self.pending[-1][0]['i'],0,'MLP_out',out)
        back=ev.add(tag+'_to_helper',marker)
        if dist:concurrent.remote_add(second,ev)
        self.ops.mix(streams[0],res[0],out if twin else out[self.cut:],post[0],self.cfg['post'])
        after=ev.add(tag+'_mhc_post',back)
        with torch.cuda.device(1):
            t=ev.stamp()
            self.ops.mix(streams[1],res[1],second,post[1],self.cfg['post'])
            a=ev.stamp()
        self.pending[-1][0].update(reverse=0 if twin else second.nbytes)
        self.pending[-1]+=((marker,back),(back,after),(t,a))
    def collect(self):
        if hasattr(self.trace.fusion,'twin'):self.trace.fusion.twin.collect()
        for row,start,end in self.marks:
            self.moves.append(dict(**row,seconds=start.elapsed_time(end)*.001))
        self.marks.clear()
        for row,*pairs in self.pending:
            for name,(a,b) in zip(('aux_pre','main_pre','forward_s','reverse_s','main_post','aux_post'),pairs):
                row[name]=a.elapsed_time(b)/1000
            self.logs.append(row)
        self.pending.clear()
