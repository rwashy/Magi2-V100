"""MAGI INT4 research candidate. Use in a dedicated process only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'baseline'))
from common import *
from scheduler import ScheduledLane,arena
from kernels import Ops
from storage import Source,StreamLane
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import math

def tiny(cfg):
    cfg.hidden_size=512
    cfg.num_heads_q=4;cfg.num_heads_kv=1;cfg.intermediate_size=1536
    r=cfg.moe_config
    r.num_heads=2;r.num_experts=16;r.split_merge_intermediate_size=1024
    r.shared_expert_intermediate_size=r.modality_specific_expert_intermediate_size=512
    return cfg

def grouped(ops,raw,rows,counts,stats,force_loop=False):
    gate,down=layout(raw)
    g=ops.unpack(FMT,gate);d=ops.unpack(FMT,down)
    pad=(max(counts)+7)//8*8
    if not force_loop and pad<=2048 and pad*len(counts)<=1.6*len(rows):
        # Bound padding, preserve expert order, make all dimensions divisible by 8.
        x=rows.new_zeros(len(counts),pad,512)
        for dst,src in zip(x.unbind(),rows.split(counts)):dst[:len(src)].copy_(src)
        mid=ops.rotate(torch.bmm(x,g.transpose(1,2)),True)
        out=torch.bmm(mid,d.transpose(1,2))
        stats['batched_groups']+=1
        stats['padded_rows']+=pad*len(counts)-len(rows)
        return torch.cat([part[:n] for part,n in zip(out.unbind(),counts)])
    stats['loop_groups']+=1
    return torch.cat([F.linear(ops.rotate(F.linear(chunk,gg),True),dd)
        for r,gg,dd in zip(rows.split(counts),g.unbind(),d.unbind()) for chunk in r.split(2048)])

@torch.inference_mode()
def heads(ops,lane,x,gate,bias,offset,i):
    with torch.cuda.device(lane.device):
        if x.device!=lane.device:lane.stats['peer_inputs']+=x.nbytes+gate.nbytes+bias.nbytes
        x,gate,bias=(z.to(lane.device) for z in (x,gate,bias))
        H,E,D=gate.shape
        assert D==512
        reuse=H==16 and len(x)>65536
        if reuse:assert x.is_contiguous() and offset==0
        out=x if reuse else torch.empty_like(x)
        for h,head,prob,order,counts in lane.routes(x,gate,bias):
            token=order//8
            src=w.rotate(head.contiguous())
            # Each route has exactly one destination. Reduce in top-k order, never via atomics.
            routed=src.new_zeros(len(x)*8,D) if getattr(lane,"surgery",None) else src.new_empty(len(x)*8,D)
            base=i*4096+(h+offset)*E
            act=[base+j for j,c in enumerate(counts) if c]
            groups=[act[j:j+8] for j in range(0,len(act),8)]
            lane.remember(i,h+offset,groups)
            pos=0
            for keys,raw in lane.batches(groups):
                lens=[counts[k-base] for k in keys]
                stop=pos+sum(lens)
                take=token[pos:stop]
                y=grouped(ops,raw,src.index_select(0,take),lens,lane.stats)
                routed.index_copy_(0,order[pos:stop],y)
                pos=stop
            assert pos==sum(counts)<=8*len(x)
            for j in range(0,len(x),2048):
                sl=slice(j,j+2048)
                acc=(routed.view(len(x),8,D)[sl].float()*prob[sl,:,None]).sum(1)
                out[sl,h].copy_(acc)
            del routed
        return out

class Engine:
    def __init__(self,source,ops,host_pages=512,device_pages=256):
        self.source=source;self.ops=ops
        self.nd=torch.cuda.device_count()
        self.pool=ThreadPoolExecutor(2) if self.nd==2 else None
        quota=arena.layout(self.nd,host_pages//self.nd)
        self.lanes=[]
        try:
            for d in range(self.nd):
                free,_=torch.cuda.mem_get_info(d)
                v=min(device_pages//self.nd,max(0,(free-6*1024**3)//PAGE))
                self.lanes.append(ScheduledLane(d,quota,v,source))
        except BaseException:
            self.close()
            arena.slabs.clear()
            raise
        self.i=None
    def __call__(self,moe,x,opts,interrupt,**kw):
        H,E=moe.num_heads,moe.num_experts
        assert H%self.nd==0 and moe.top_k==8 and moe.route_scale==5.16 and moe.d_head==512 and moe.d_expert==2048
        src=x.view(-1,H,512)
        r=moe.router.weight.view(H,E,512)
        b=moe.router.expert_bias.view(H,E)
        if self.nd==1:return heads(self.ops,self.lanes[0],src,r,b,0,self.i).flatten(1)
        a=H//2
        parts=[(src[:,j:j+a].contiguous(),r[j:j+a],b[j:j+a]) for j in (0,a)]
        torch.cuda.synchronize(x.device)
        jobs=[self.pool.submit(heads,self.ops,lane,*parts[k],k*a,self.i) for k,lane in enumerate(self.lanes)]
        outputs=[job.result() for job in jobs]
        sync()
        self.lanes[1].stats['peer_outputs']+=outputs[1].nbytes
        return torch.cat([z.to(x.device) for z in outputs],1).flatten(1)
    def close(self):
        if self.pool:self.pool.shutdown()
        for lane in self.lanes:lane.close()

class Model(s.StreamingTransformer):
    def __init__(self,session,on_layer,interrupt,opts,device):
        src=session.engine.source
        self.session=session
        super().__init__(None,opts,device,on_layer,interrupt,src.cfg,files=src.files)
    def _run_layers(self,hidden,rope,ctx):
        sess=self.session
        engine=sess.engine
        step=len(sess.steps)
        stats0=[lane.stats.copy() for lane in engine.lanes]
        sync(); t0=clock()
        times=[]; checks=[]; masks=[]
        for i in sess.indices:
            self.interrupt()
            if i%4==0:
                for lane in engine.lanes:lane.budget()
            engine.i=i
            t=clock()
            for lane in engine.lanes:lane.enter(i)
            s.run_layer(self.files[i+1],i,hidden,rope,ctx,self.cfg,self.options,self.interrupt)
            for lane in engine.lanes:lane.finish()
            masks.append(torch.stack([torch.isfinite(z).all() for z in hidden.split(2048)]).all())
            if step==0 and i in (0,2,19,37,39):checks.append((i,torch.stack([z.abs().max() for z in hidden.split(2048)]).max()))
            sync()
            times.append(clock()-t)
            self.on_layer()
        if not torch.stack(masks).all():raise FloatingPointError('nonfinite layer')
        sess.steps.append(dict(step=step+1,tokens=len(hidden),wall_s=clock()-t0,layer_s=times,
          maxima={i:float(t) for i,t in checks},lanes=[dict(l.stats-b) for l,b in zip(engine.lanes,stats0)]))
        if sess.pressure and step==0:
            for lane in engine.lanes:lane.budget(True)

class Session:
    def __init__(self,engine,indices,pressure=False):
        self.engine=engine;self.indices=indices;self.pressure=pressure
        self.steps=[]
    @contextlib.contextmanager
    def open(self,root,swap,device,on_layer,interrupt,cfg,files=None):
        obj=Model(self,on_layer,interrupt,swap,device)
        try:yield obj
        finally:obj.close()

def run_sample(*args,**kwargs):
    if not arena.lock.acquire(blocking=False):
        raise RuntimeError('One exclusive sampling session at a time')
    try:
        return _run_sample(*args,**kwargs)
    except BaseException:
        arena.slabs.clear()
        raise
    finally:
        arena.lock.release()

def _run_sample(ops,config,source,indices,text,steps,shape,first=None,refs=None,
               pressure=False,host=512,vram=256,interrupt=lambda:None,seed=7891):
    """Pass CPU/GPU prompt features. Returns FP32 video and normalized audio latents on CPU, plus metrics."""
    eng=Engine(source,ops,host,vram)
    sess=Session(eng,indices,pressure)
    progress=[]
    opts=s.Swap(8,256,True,False)
    old={}
    def replace(mod,name,value):
        old[mod,name]=getattr(mod,name)
        setattr(mod,name,value)
    try:
        replace(sm,'config',lambda:config)
        replace(s,'safe_open',source.open)
        replace(s,'_experts',eng)
        replace(w,'unpack',ops.unpack)
        replace(m,'attention_with_sinks',flash)
        replace(s.StreamingTransformer,'__call__',torch.inference_mode()(s.StreamingTransformer._split_call if eng.nd==2 else s.StreamingTransformer.__call__))
        sync()
        for d in range(eng.nd):torch.cuda.reset_peak_memory_stats(d)
        t=clock(); io=proc.io_counters()
        v,a=sm.sample(None,opts,text,*shape,steps,seed,torch.device('cuda:0'),first_frame=first,
                      references=refs,session=sess,progress=lambda n,total:progress.append(n),interrupt=interrupt)
        sync()
        report=dict(seconds=clock()-t,io=delta_io(io),layers=len(progress),steps=sess.steps,
                    lanes=[dict(l.stats) for l in eng.lanes],source_ram=source.ram,
                    allocated=[torch.cuda.max_memory_allocated(d) for d in range(eng.nd)],
                    reserved=[torch.cuda.max_memory_reserved(d) for d in range(eng.nd)],
                    peak_ws=proc.memory_info().peak_wset,private=proc.memory_info().private)
        assert len(progress)==len(indices)*steps and len(sess.steps)==steps
        for info in report['lanes']:
            info['wasted_pages']=info['predicted']-info['predicted_used']
            assert info['wasted_pages']>=0
            assert info.get('requests',0)+info['wasted_pages']==sum(info.get(k,0) for k in ['gpu_hits','ram_hits','disk_pages'])
        for name,tensor in [('video',v),('audio',a)]:
            report[name]=dict(shape=list(tensor.shape),rms=float(tensor.square().mean().sqrt()),
                     hash=hashlib.sha256(tensor.numpy().tobytes()).hexdigest())
        if first is not None:assert torch.equal(first.cpu(),v[:,:1])
        return v,a,report
    finally:
        for (mod,name),value in old.items():setattr(mod,name,value)
        eng.close()

def local_int4(root,text,shape,host_gib=48,gpu_gib=4,interrupt=lambda:None):
    """Offline entry for a complete local INT4 index, no downloading. Call after init in a dedicated process."""
    config=load_config(str(cfgfile))
    source=Source(config.arch_config,range(40),Path(root))
    load_flash()
    return run_sample(Ops(),config,source,range(40),text,16,shape,
                      host=int(host_gib*1024**3//PAGE),vram=int(gpu_gib*1024**3//PAGE),interrupt=interrupt)
