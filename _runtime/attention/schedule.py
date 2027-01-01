"""Preserve the scheduler coefficients, modality slices, original top-8 and sinks."""
import inspect,textwrap,time
import torch
from geometry import N,TEXT,VIDEO,AUDIO,CUT,BASE,UPPER
from twins import Flash
from dual_streams import feed

def flash(q,k,v,sinks,valid,**kw):
    # Exact original V100 varlen operation for the full key range, 16 Q heads
    # per call. Chunk only the independent corrections after the softmax.
    n,H,D=q.shape
    assert q.dtype==torch.float16 and H==32 and D==128 and valid==n
    cu=torch.tensor([0,valid],dtype=torch.int32,device=q.device)
    op=torch.ops.comfy_v100_flash_attn_cuda.varlen_fwd
    y=torch.empty_like(q)
    r=H//k.shape[1]
    for h in (0,16):
        sl=slice(h,h+16)
        kv=slice(h//r,(h+16)//r)
        a,b,c=q[:,sl].contiguous(),k[:,kv].contiguous(),v[:,kv].contiguous()
        out,lse,*tmp=op(a,b,c,None,cu,cu,None,None,None,None,valid,valid,0.,D**-.5,False,False,-1,-1,0.,False,1,None)
        del a,b,c,tmp
        mass=(lse.reshape(-1,lse.shape[-1])[:,:valid].T-sinks[sl]).sigmoid()
        for start in range(0,n,4096):
            block=slice(start,start+4096)
            y[block,sl].copy_(out[block].float()*mass[block,:,None])
        del mass,out,lse
    return y

class Events:
    def __init__(self):self.spans={}
    def stamp(self):
        a=torch.cuda.Event(enable_timing=True)
        a.record()
        return a
    def add(self,name,start,end=None):
        assert name not in self.spans
        last=self.stamp() if end is None else end
        self.spans[name]=(start,last)
        return last
    def durations(self):
        data={k:a.elapsed_time(b)/1000 for k,(a,b) in self.spans.items()}
        if 'shared' in self.spans:
            origin,stop=self.spans['experts_with_gather']
            start=self.spans['shared'][0]
            end=self.spans['modality'][1]
            data['overlap']=max(0,min(origin.elapsed_time(stop),origin.elapsed_time(end))-max(0,origin.elapsed_time(start)))/1000
        return data

def mlp(s,layer,x,ctx,opts,check,ev,concurrent):
    start=ev.stamp()
    if 'mlp_norm' not in ev.spans:
        s._norm_modality_inplace(layer.pre_norm,x,ctx.sizes,opts.token_chunk)
        start=ev.add('mlp_norm',start)
    if isinstance(layer,s.m.MLP):
        y=s._ffn(x,layer.gate_up_proj,layer.down_proj,ctx.sizes,opts)
        ev.add('dense_ffn',start)
        return y
    assert all(p.matrix.fmt=='convrot_w4a4' and p.matrix.rotated for p in
               (layer.split_linear,layer.shared_gate_up_proj,layer.modality_gate_up_proj))
    local=bool(getattr(concurrent,'side_norm',None) is not None)
    if local:
        from row_mlp import pre,post
        split=pre(s,layer,x,opts,concurrent)
    else:split=layer.split_linear(x,opts.token_chunk,rotated=False)
    start=ev.add('split',start)
    if concurrent:concurrent.prepare(s,layer,x,ctx,opts,ev,start)
    routed=s._experts(layer.moe_mlp,split,opts,check,staging=None,on_consumed=None)
    del split
    start=ev.add('experts_with_gather',start)
    routed=post(layer,routed,opts,concurrent) if local else layer.merge_linear(routed,opts.token_chunk)
    start=ev.add('merge',start)
    if concurrent:shared,start=concurrent.collect(ev,start)
    else:shared,start=feed(s,layer,x,ctx,opts,ev,start)
    if local:
        routed.add_(shared[CUT:])
        if concurrent.local_start<CUT:
            # Only the border that GPU 0 processed for the helper is returned.
            sl=slice(concurrent.local_start,CUT)
            extra=shared[sl].to(1,non_blocking=True)
            with torch.cuda.device(1):
                concurrent.side_output[sl].add_(extra)
    elif hasattr(concurrent,'remote_add'):routed[concurrent.local_start:].add_(shared[concurrent.local_start:])
    else:routed.add_(shared)
    ev.add('add',start)
    return routed

def install(e,trace,check,phase,progress,policy):
    s=e.s
    # Full native time grid. Observe the FP32 result of each actual Euler update in RAM.
    split_rows=trace.plan['profile']=='bridge'
    adapter_call=s.StreamingTransformer.__call__
    def current(model):
        return trace.plan.get('series',trace.plan['layout']*6)[len(model.session.steps)]
    e.Model._cut=lambda self:CUT if current(self) in 'DEFG' else BASE
    def prefix(model,x):
        mode=current(model)
        if mode in 'ADEFG':return x.to('cuda:1')
        full=x.new_empty(UPPER,x.shape[1],device='cuda:1')
        full[:BASE].copy_(x)
        return full
    e.Model._balance_prefix=prefix
    attention=Flash(flash,32)
    fast=policy in ('baseline','balanced')
    if fast:
        from wide import Wide,project
        from exact import Core
        from select_ops import choose
        config=choose()
        trace.other['opt']=config
        wide=Wide()
        if split_rows:trace.staging=(wide,config)
        if trace.plan.get('fusion'):
            from fusion import Fusion
            trace.fusion=wide.projector=Fusion(s,trace.plan['fusion'])
        from ranges import exact_path
        import json
        from pathlib import Path
        config['layout']='direct16'
        attention=exact_path(wide,'direct16')
        if trace.plan['treatment']!='dense':
            from integration import Sparse
            attention.fn=Sparse(wide,trace.plan['treatment'])
            attention.fn.mapping=trace.plan['devices']
            if trace.plan.get('recipe'):
                attention.fn.recipe=trace.plan['recipe']
                attention.fn.cut=trace.plan['cut']
        torch.cuda.set_device(0)
    e.flash=attention
    stats=[]
    def forward(self,hidden,rope,ctx):
        if split_rows:
            assert [x.shape for x in hidden]==[(N-self._cut(),24576),(len(hidden[1]),24576)] and len(hidden[1]) in (CUT,BASE,UPPER) and all(v.device.index==j for j,v in enumerate(hidden))
        else:assert hidden.shape==(N,24576) and hidden.device==torch.device('cuda:1')
        assert rope.device==torch.device('cuda:0')
        sess=self.session
        if trace.plan['treatment']!='dense':
            assert list(ctx.sizes)==[VIDEO,AUDIO,TEXT]
            assert torch.equal(ctx.perm,torch.arange(N,device=ctx.perm.device))
        eng=sess.engine
        step=len(sess.steps)+1
        assert 1<=step<=6 and len(attention.units)==(step-1)*40
        sess.observer=trace.observer
        before=[l.stats.copy() for l in eng.lanes]
        if step>1:
            assert trace.retire.future is trace.retire.pending is None and not trace.priority.pending
            trace.priority.owner.population.clear()
            for lane in eng.lanes:lane.reopen(step)
        trace.step=step
        if trace.plan.get('study'):
            trace.pipe.mode=trace.plan['study'][step-1]
            e.row_borrow=trace.pipe.mode in ('C','T','U','P','V','L','M','N','K')
            trace.priority.advance=trace.pipe.mode!='E'
        if split_rows:
            storage=trace.bridge.start(hidden,step,trace.concurrent)
        e.sync()
        t=time.perf_counter()
        layers=[];masks=[];checks={}
        for i in sess.indices:
            check()
            start=time.perf_counter()
            if split_rows:
                hidden=trace.bridge.relocate(storage,i,trace.concurrent)
            for l in eng.lanes:l.budget()
            eng.i=i
            for l in eng.lanes:l.enter(i)
            if i==0 and hasattr(trace,'priority'):trace.priority.warm(eng.lanes,2)
            rec=dict(step=step,i=i,enter=trace.us(start),sizes=list(ctx.sizes))
            ev=Events()
            path=self.files[i+1]
            with s.safe_open(path,framework='pt',device='cpu') as f:
                with torch.device('meta'):layer=e.m.TransformerLayer(self.cfg,i)
                s._load(f,layer,f'block.layers.{i}.',self._device,None,source=path)
                streams=tuple(u.view(len(u),layer.n,-1) for u in hidden) if split_rows else hidden.view(len(hidden),layer.n,-1)
                for attn,branch in ((True,layer.mhc_attn),(False,layer.mhc_mlp)):
                    key='attention' if attn else 'mlp'
                    phase(i,key)
                    if not attn and hasattr(trace,'priority'):
                        trace.priority.ready(i)
                        if getattr(trace.priority,'advance',False):trace.priority.ahead(i+1)
                    if split_rows:
                        distributed=not attn and 2<=i<=37
                        post,res,x=trace.bridge.begin(i,key,branch,streams,layer.mlp,ctx,self.options,ev,trace.concurrent)
                    else:
                        branch.to(hidden.device)
                        with torch.cuda.device(1):
                            a=ev.stamp()
                            if fast and config['pre'] is not None:
                                post,res,x=project(s,wide,branch,streams,ctx.sizes,self.options.token_chunk,config['pre'])
                            else:post,res,x=s._branch_inputs(branch,streams,ctx.sizes,self.options.token_chunk)
                            a=ev.add(key+'_mhc_pre',a)
                            if hasattr(trace,'study'):trace.study.layers(key,i,step,x,'in')
                            distributed=not attn and policy=='balanced' and 2<=i<=37
                            if distributed:
                                trace.concurrent.normalize(layer.mlp,x,ctx,self.options,ev,i)
                                a=ev.stamp()
                        x=x.to(self._device)
                        with torch.cuda.device(1):ev.add(key+'_to_main',a)
                    rec[key+'_start']=trace.us(time.perf_counter())
                    if attn:
                        a=ev.stamp()
                        out=s._attention(layer.attention,x,rope,ctx,self.options)
                        u,_,_,v,_,_=attention.units[-1]
                        ev.add('qkv_rope',a,u)
                        ev.add('flash',u,v)
                        ev.add('out_proj',v)
                    else:
                        rec['before_mlp']=[torch.cuda.memory_allocated(d) for d in (0,1)]
                        out=mlp(s,layer.mlp,x,ctx,self.options,check,ev,trace.concurrent)
                        rec['peak_so_far']=[torch.cuda.max_memory_allocated(d) for d in (0,1)]
                    del x
                    if split_rows:
                        trace.bridge.finish(key,streams,post,res,out,ev,trace.concurrent,distributed)
                        rec[key+'_end']=trace.us(time.perf_counter())
                    else:
                        a=ev.stamp()
                        out=out.to(hidden.device)
                        ev.add(key+'_to_helper',a)
                        if distributed:trace.concurrent.remote_add(out,ev)
                        rec[key+'_end']=trace.us(time.perf_counter())
                        with torch.cuda.device(1):
                            if hasattr(trace,'study'):trace.study.layers(key,i,step,out,'out')
                            a=ev.stamp()
                            if fast and config['post'] is not None:
                                wide.mix(streams,res,out,post,config['post'])
                            else:
                                for sl,_,_ in s.chunks(ctx.sizes,self.options.token_chunk):
                                    streams[sl].copy_(branch.post(streams[sl],out[sl],post[sl],res[sl]))
                            ev.add(key+'_mhc_post',a)
                    del out,post,res
                del layer,branch,streams
            for l in eng.lanes:l.finish()
            with torch.cuda.device(1):
                # Never materialize an extra sequence-wide FP32 activation.
                if split_rows:
                    mx=torch.stack([torch.stack([v.abs().max() for v in part.split(2048)]).max().to(1) for part in hidden]).max()
                else:mx=torch.stack([v.abs().max() for v in hidden.split(2048)]).max()
                masks.append(torch.isfinite(mx))
            e.sync()
            if split_rows:trace.bridge.collect()
            if hasattr(trace,'study'):trace.study.prof[-1]['collect_s']=trace.study.collect()
            if policy=='balanced' and 2<=i<=37:trace.concurrent.feedback(eng,ev)
            if fast and 2<=i<=37:
                for info in trace.layers[-2:]:
                    assert info['layer']==i
                    if step==1 and not trace.plan.get('recipe') and trace.expected[info['lane'],i]!=info['routes']:
                        raise ArithmeticError(('first route mismatch',i,info['lane']))
            if i in (0,2,19,37,39):checks[i]=float(mx)
            if not bool(masks[-1]):raise FloatingPointError(('nonfinite hidden',i))
            if hasattr(trace,'retire'):trace.retire(i,eng)
            rec.update(end=trace.us(time.perf_counter()),alloc=[torch.cuda.memory_allocated(d) for d in (0,1)],
                       reserved=[torch.cuda.memory_reserved(d) for d in (0,1)])
            rec['gpu_s']=ev.durations()
            if 'shared' in ev.spans:
                pr=eng.lanes[0].probe
                rec['side_us']=[trace.us(pr.offset)+round(pr.anchor.elapsed_time(event)*1000)
                                for event in (ev.spans['shared'][0],ev.spans['modality'][1])]
            stats.append(rec)
            layers.append(time.perf_counter()-start)
            self.on_layer()
            progress((step-1)*40+i+1)
        if split_rows:
            trace.bridge.relocate(storage,40,trace.concurrent)
            e.sync()
            trace.bridge.collect()
        sess.steps.append(dict(step=step,lanes=[dict(l.stats-b) for l,b in zip(eng.lanes,before)],tokens=N,wall_s=time.perf_counter()-t,layer_s=layers,maxima=checks))
    e.Model._run_layers=forward
    return attention,stats
