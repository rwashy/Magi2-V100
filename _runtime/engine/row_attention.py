"""Dispatch projections by token and attention by head. Always use the original 256-row GEMM order."""
import torch
from torch.nn import functional as F
from twins import stamp
from geometry import N,TEXT
BLOCK=2048
from geometry import CUT,END,VIDEO,AUDIO,UPPER

def project_when_ready(join,dev,stop,block):
    # No partial reductions: each projected row sees the complete 64-head tensor.
    if not join:return range(0,stop,block)
    def order():
        cut=join['rows']
        assert cut<=4096 and stop%block==0
        extent=((cut+block-1)//block)*block
        edge=stop-extent if dev else extent
        yield from (range(0,edge,block) if dev else range(edge,stop,block))
        begin=stamp()
        torch.cuda.current_stream().wait_event(join['events'][-1])
        join['fence']=(begin,stamp())
        join['overlap_rows']=stop-extent
        yield from (range(edge,stop,block) if dev else range(0,edge,block))
    return order()

class Project:
    def __init__(self,d,fusion,rope_dim):
        self.f=fusion.op
        self.s=fusion.s
        self.d=d
        self.stream=torch.cuda.Stream(device=d)
        with torch.cuda.device(d),torch.cuda.stream(self.stream):
            def make(*dims,fp=False):
                return torch.zeros(*dims,device=d,dtype=torch.float32 if fp else torch.float16)
            self.x=make(BLOCK,6144)
            self.q=make(BLOCK,64,128)
            self.k=make(BLOCK,8,128)
            self.v=make(BLOCK,8,128)
            self.g=make(BLOCK,64,fp=True)
            self.rope=make(BLOCK,rope_dim,fp=True)
            self.w=make(10240,6144)
            self.p=self.w.flatten()[:6144*8192].view(6144,8192)
            self.nw=make(6144,fp=True)
            self.qw=make(128,fp=True)
            self.kw=make(128,fp=True)
            self.gw=make(64,6144,fp=True)
            self.qa,self.qb=make(32,6144),make(10240,32)
            self.pa,self.pb=make(32,8192),make(6144,32)
            self.graph=[]
            for op in (self.qkv,self.proj):
                op()
                self.stream.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=self.stream,capture_error_mode='thread_local'):
                    op()
                graph.replay()
                self.stream.synchronize()
                self.graph.append(graph)
    def qkv(self):
        from fused_ops import current
        if current and 'qkv' in current.enabled and self.rope.size(1)==96 and self.f.mode==0:
            return current.qkv(self)
        for j in range(0,BLOCK,256):
            sl=slice(j,j+256)
            y=self.f.norm(self.x[sl],self.nw)
            self.g[sl].copy_(F.linear(y.float(),self.gw).sigmoid_())
            raw=F.linear(self.s.rotate(y),self.w)
            raw.add_(F.linear(F.linear(y,self.qa),self.qb))
            self.f.qkv(raw,self.qw,self.kw,self.rope[sl],self.q[sl],self.k[sl],self.v[sl])
    def proj(self):
        for j in range(0,BLOCK,256):
            sl=slice(j,j+256)
            part=self.f.gate(self.q[sl],self.g[sl])
            torch.mm(self.s.rotate(part),self.p.T,out=self.x[sl])
            self.x[sl].add_(F.linear(F.linear(part,self.pa),self.pb))
    def sides(self,a,layer=None):
        # Transfer only compact parameters. Each GPU expands the packed weight locally.
        traffic=0
        targets=(self.nw,self.gw,self.qw,self.kw,self.qa,self.qb,self.pa,self.pb)
        sources=(a.pre_norm.weight,a.linear_g.weight,a.q_norm.weight,a.k_norm.weight,
                 a.linear_qkv.v3.a,a.linear_qkv.v3.b,a.linear_proj.v3.a,a.linear_proj.v3.b)
        if hasattr(self,'memo'):
            assert self.d==1 and 2<=layer<=37
            size=sum(t.nbytes for t in targets)
            stream=torch.cuda.current_stream(1).cuda_stream
            if layer in self.memo:
                prev,frozen=self.memo[layer]
                if stream==prev:
                    for dst,src in zip(targets,frozen,strict=True):dst.copy_(src)
                    self.reused_B+=size
                    return 0
        for dst,source in zip(targets,sources,strict=True):
            assert dst.numel()==source.numel() and dst.dtype==source.dtype and source.is_contiguous()
            dst.copy_(source.view_as(dst),non_blocking=True)
            traffic+=source.nbytes
        if hasattr(self,'memo') and layer not in self.memo and self.resident_B+size<=self.max_bytes:
            self.memo[layer]=(stream,tuple(t.clone() for t in targets))
            self.resident_B+=size
        return traffic
    def compute(self,stage,a,x,rope,q,k,v,g,tiles=None,return_join=None):
        t=stamp()
        p=(a.linear_qkv,a.linear_proj)[stage]
        w=(self.w,self.p)[stage]
        expanded=p.weight_for(0,x.device)
        assert expanded.shape==w.shape and expanded.dtype==w.dtype and p.v3.scale==1.
        w.copy_(expanded)
        del expanded
        start=stamp()
        limit=len(x) if self.d else len(x)-(N-END)
        assert limit%BLOCK==0
        for j in project_when_ready(return_join,self.d,limit,BLOCK):
            sl=slice(j,j+BLOCK)
            if stage==0:
                self.x.copy_(x[sl])
                self.rope.copy_(rope[sl])
                self.graph[0].replay()
                q[sl].copy_(self.q)
                k[sl].copy_(self.k)
                v[sl].copy_(self.v)
                g[sl].copy_(self.g)
                if tiles is not None:tiles.append((j,j+BLOCK,torch.cuda.current_stream().record_event()))
            else:
                self.g.copy_(g[sl])
                self.q.copy_(q[sl])
                self.graph[1].replay()
                x[sl].copy_(self.x)
        if not self.d:
            # Leave real calls (and the ordinary Delta.add FP32 probes) on all partial blocks.
            for pos,_,sizes in self.s.chunks([VIDEO-END,AUDIO,TEXT],256):
                sl=slice(pos.start+limit,pos.stop+limit)
                if not stage:
                    y=self.f.norm(x[sl],a.pre_norm.weight)
                    g[sl].copy_(a.linear_g(y.float(),sizes).sigmoid_())
                    raw=p.v3.add(F.linear(self.s.rotate(y),w),y)
                    self.f.qkv(raw,a.q_norm.weight,a.k_norm.weight,rope[sl],q[sl],k[sl],v[sl])
                else:
                    part=self.f.gate(q[sl],g[sl])
                    torch.mm(self.s.rotate(part),w.T,out=x[sl])
                    p.v3.add(x[sl],part)
            p.v3.rows+=END
            p.v3.calls+=END//256
            assert p.v3.rows==N*p.v3.bindings
        if tiles is not None and not self.d:tiles.append((limit,len(x),torch.cuda.current_stream().record_event()))
        return t,start,stamp()

class RowAttention:
    def __init__(self,trace,attention,rope_dim):
        self.trace=trace
        self.att=attention
        assert trace.fusion.enabled.issuperset(('pre','qkv','gate')) and attention.width==16
        self.op=[Project(d,trace.fusion,rope_dim) for d in (0,1)]
        self.rows=trace.other['row_projection']=[]
        self.events=[]
        self.last=-1
    def run(self,a,x,y,rope,ctx,options):
        cut=len(y)
        assert options.token_chunk==256 and len(x)+cut==N==ctx.valid and list(ctx.sizes)==[VIDEO,AUDIO,TEXT]
        assert x.is_contiguous() and y.is_contiguous() and cut%BLOCK==0 and len(rope)==N
        assert a.linear_g.num_modality==a.pre_norm.num_modality==a.q_norm.num_modality==a.k_norm.num_modality==1
        assert a.q_norm.eps==a.k_norm.eps==a.pre_norm.eps==1e-6
        assert a.linear_qkv.matrix.rotated and a.linear_proj.matrix.rotated
        att=self.att
        rec=dict(step=self.trace.step,i=len(att.units)%40,rows=cut,rope_B=0)
        if self.last!=self.trace.step:
            self.rope=rope[:cut if self.trace.bridge.mode in "DEFG" else UPPER].to(1,non_blocking=True)
            self.last=self.trace.step
            rec['rope_B']=self.rope.nbytes
        assert rope.size(1)==self.op[0].rope.size(1),(rope.shape,self.op[0].rope.shape)
        # Only the main Q has the original 8192 stride for its sparse groups.
        def buffers(z,n):
            return [z.new_empty(n,h,128) for h in (64,8,8)]
        q,k,v=buffers(x,N)
        balanced=getattr(self.trace,'pipe',None) and self.trace.pipe.mode in ('A','B','C','T','U','P','V','L','M','N','K')
        if balanced:
            rec['compute_feedback']=self.trace.pipe.mode in 'TUPVLMNK'
            rec['overlap']=self.trace.pipe.mode in 'UPVLMNK'
            rec['early_return']=self.trace.pipe.mode in 'VLMNK'
            rec['defer_projection']=rec['early_return']
            more=self.trace.pipe.balance.plan(rec)
            right=[y.new_empty(cut+more,64,128),y.new_empty(cut,8,128),y.new_empty(cut,8,128)]
        else:right=buffers(y,cut)
        gates=[z.new_empty(len(z),64,dtype=torch.float) for z in (x,y)]
        pipe=self.trace.bridge.mode in 'EFG'
        early=self.trace.bridge.mode in 'FG'
        tiles=[[],[]] if early else [None,None]
        transfer=None
        if early:
            aux=[a1.new_empty(N,a1.size(1)//2,128) for a1 in right]
            allocated=[torch.cuda.current_stream(d).record_event() for d in (0,1)]
        stripe=pipe and self.trace.pipe.mode in ('S','X','A','B','C','T','U','P','V','L','M','N','K')
        if pipe:sink1=(a.sinks if stripe else a.sinks[32:]).to(1,non_blocking=True)
        with torch.cuda.device(1):
            rec['side_B']=self.op[1].sides(a,rec['i'])
        self.op[0].sides(a)
        stages={}
        with torch.cuda.device(1):
            stages['helper_qkv']=self.op[1].compute(0,a,y,self.rope,*right,gates[1],tiles[1])
        stages['main_qkv']=self.op[0].compute(0,a,x,rope[cut:],q[cut:],k[cut:],v[cut:],gates[0],tiles[0])
        if hasattr(self.trace,'wire') and rec['i'] in self.trace.wire.sample_at:
            self.trace.wire.capture(rec['i'],0,'in',q[cut:,32:],k[cut:,4:],v[cut:,4:])
            self.trace.wire.capture(rec['i'],1,'in',right[0][:,:32],right[1][:,:4],right[2][:,:4])

        if stripe:
            assert not early and cut==CUT
            op=self.trace.pipe.balance if balanced else self.trace.pipe.stripe
            op.run(self.trace.pipe,att,[q,k,v],right,[a.sinks,sink1],rec)
            z=right[0][:cut]
            del k,v,right
        elif pipe:
            assert cut==CUT
            if early:
                transfer=self.trace.pipe.feed([q,k,v],right,aux,cut,allocated,tiles)
                rec['blocks']=[len(z) for z in tiles]
            else:
                aux=[a1.new_empty(N,a1.size(1)//2,128) for a1 in right]
            for temp,b in zip(aux,right):
                temp[:cut].copy_(b[:,b.size(1)//2:])
            self.trace.pipe.attention(att,[q,k,v],right,aux,[a.sinks,sink1],cut,rec,transfer)
            z=right[0]
            del k,v,right,aux,temp,b
        else:
            t0=stamp()
            aux=[]
            for left,b in zip((q,k,v),right):
                h=b.shape[1]//2
                temp=b.new_empty(N,h,128)
                temp[:cut].copy_(b[:,h:])
                temp[cut:].copy_(left[cut:,h:].contiguous(),non_blocking=True)
                left[:cut,:h].copy_(b[:,:h].contiguous().to(0,non_blocking=True))
                aux.append(temp)
            z=right[0]
            del right,b,left,temp
            aux.append(a.sinks[32:].to(1,non_blocking=True))
            rec['send_B']=sum(vv.nbytes for vv in aux)
            att.forward+=rec['send_B']
            t1=stamp()
            def groups(q1,k1,v1,sinks):
                for h in (0,16):
                    sl=slice(h,h+16)
                    kv=slice(h//8,h//8+2)
                    att.fn.group(q1[:,sl],k1[:,kv],v1[:,kv],sinks[sl],q1[:,sl])
            with torch.cuda.device(1):
                u=stamp()
                groups(*aux)
                w=stamp()
            groups(q,k,v,a.sinks)
            t2=stamp()
            del k,v
            # Keep local head halves, exchange only missing heads of each output row.
            z[:,32:].copy_(aux[0][:cut])
            z[:,:32].copy_(q[:cut,:32].contiguous().to(1,non_blocking=True))
            q[cut:,32:].copy_(aux[0][cut:].to(0,non_blocking=True))
            rec['receive_B']=aux[0].nbytes
            att.reverse+=rec['receive_B']
            del aux
            att.units.append((t0,t1,t2,stamp(),u,w))
            att.widths.append([16,16])
        if hasattr(self.trace,'wire') and rec['i'] in self.trace.wire.sample_at:
            # Output halves are observed after the original, exact transfer. The
            # recorded source label refers to the device that computed the heads.
            self.trace.wire.capture(rec['i'],0,'out',z[:,:32])
            self.trace.wire.capture(rec['i'],1,'out',q[cut:,32:])
        def delivery(d):
            j=rec.get('_return')
            return j if rec.get('defer_projection') and j and j['owner']==d else None
        with torch.cuda.device(1):
            stages['helper_proj']=self.op[1].compute(1,a,y,None,z,None,None,gates[1],return_join=delivery(1))
        stages['main_proj']=self.op[0].compute(1,a,x,None,q[cut:],None,None,gates[0],return_join=delivery(0))
        self.events.append((rec,stages,transfer))
        return x
    def collect(self):
        for rec,stages,transfer in self.events:
            if rec.get("layout")=="balanced_query":self.trace.pipe.balance.collect(rec)
            if transfer:
                for d,name in enumerate(('main','helper')):
                    # Positive = first Q tile finished copying to host before
                    # this GPU completed its entire projected local row range.
                    rec['first_'+name+'_ms']=transfer[2][d].elapsed_time(stages[name+'_qkv'][2])
            for op,(a,b,c) in stages.items():
                rec[op+'_load_s']=a.elapsed_time(b)/1000
                rec[op+'_s']=b.elapsed_time(c)/1000
            self.rows.append(rec)
        self.events.clear()
