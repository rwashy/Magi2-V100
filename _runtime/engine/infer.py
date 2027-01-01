"""Isolated six-step 720p v3 denoising, real weights and live CPU text features only."""
from pathlib import Path
import os,sys,json,hashlib,mmap,time,struct
here=Path(__file__).resolve().parent
root=here.parent
sys.path[:0]=[str(here),str(root/"attention"),str(root)]+[str(root/x) for x in ('wide_ops','transfer','residency','broker_ops',
    'stream_ops','gemm','prefill_ops',
    'mapping','pipeline','dma_ops','striped','prefetch','av','paging_ops','lora','projection')]
sys.path.append(str(root/'projection_ops'))
import psutil,pynvml as nv
mode,tag,opts,name,policy=sys.argv[1:]
plan=json.loads(opts)
import geometry
geometry.configure(plan)
from geometry import N,TEXT,STEPS,VSHAPE,ASHAPE
assert __debug__ and mode=='dual' and policy in ('baseline','balanced') and name.replace('_','').isalnum()
assert plan['geometry']==json.loads(json.dumps(vars(geometry.dimensions(plan)))) and plan['steps']==6 and plan['execute_steps']==STEPS
assert plan['devices']==[0,1]
seed,=plan['seeds']
assert plan['strength']==1. and plan['vram']==0
out=Path(__import__('os').environ['MAGI_AV_TEMP'])/name
status=mmap.mmap(-1,128,tagname=tag)
nv.nvmlInit()
cards=[nv.nvmlDeviceGetHandleByIndex(i) for i in (1,0)]
pauses=[]
from gpu_guard import foreign_client
def occupied():
    for d,c in zip((1,0),cards):
        if foreign_client(d,c) is not None:
            return d,"external client"
def check():
    task=occupied()
    if task is None:return
    # Short-lived WDDM contexts may vanish on their own. Submit no new
    # layers while another program has the device. Never terminate it.
    t=time.perf_counter()
    while task is not None:
        if time.perf_counter()-t>15:raise RuntimeError(('Yield to other task',task))
        time.sleep(.25)
        task=occupied()
    pauses.append(time.perf_counter()-t)
check()
from candidate import Runtime
from mapped import load_dense
from recipes import profile
p=dict(profile(plan['shape'][2]),fork=False,name=policy)
engine=Runtime(Path(os.environ['MAGI_AV_MODEL']),devices=tuple(plan['devices']),ram_gib=plan['ram'],vram_gib=plan['vram'],seed=seed)
e=engine.e;torch=e.torch
sys.path.insert(0,str(here))
for d in (0,1):
    physical=plan['devices'][d]
    pci=nv.nvmlDeviceGetPciInfo(nv.nvmlDeviceGetHandleByIndex(physical))
    import ctypes as ct
    bus=ct.create_string_buffer(32)
    assert ct.WinDLL('nvcuda').cuDeviceGetPCIBusId(bus,len(bus),d)==0
    assert int(bus.value.decode().split(':')[-2],16)==pci.bus,(physical,bus.value,pci.bus)
    assert torch.cuda.get_device_properties(d).total_memory>=15.9*2**30
    torch.cuda.set_per_process_memory_fraction(.827,d)
torch.cuda.set_device(0)
assert e.sm.lengths(*plan["shape"][2:])==(VSHAPE[1],ASHAPE[0])
assert engine.cfg.evaluation_config.shift==7 and engine.cfg.evaluation_config.audio_shift==3
from adapter import Adapter,SHA
assert SHA==plan['lora_sha256']
from paging import Tracker
from fused_projection import Projections
from dispatch import LongProjection
from meter import Trace,install
from transit import connect
from headbank import stream_heads
from budget_layout import Layout
from scheduler import remaining,GiB
from storage import Memory
import schedule
e.grouped=LongProjection(Projections(e,algo=1))
e.experiment=plan['experiment']
trace=Trace()
trace.plan=plan
zreader=None
if plan.get('study'):
    if plan.get('series'):
        assert plan['series']=='E'*STEPS and len(plan['study'])==STEPS
    else:
        assert plan['layout']=='E' and plan['executor'] in ('U','N','K') and plan['study']==plan['executor']*STEPS
    if set(plan['study'])&set('ZOQIJRHSXDABCTUPVLMNK'):
        from zreader import Source,available
        if available():
            zreader=Source()
            trace.other['zip_jobs']=zreader.jobs
trace.other['origin']=trace.zero
trace.other['guard_pauses_s']=pauses
opt=plan['profile']
e.borrow_main=opt in ('lean','bridge')
if opt in ('compute','tuned','lean','bridge'):
    from merge import Merge
    e.merge8=Merge()
    trace.other['merge8']=e.merge8.check(N)
if opt=='tuned':
    e.return_streams=[torch.cuda.Stream(device=d) for d in (0,1)]
sys.path.insert(0,str(here))
import dynamic
assert Path(dynamic.__file__).parent==here
from sequence import Observe
import scheduler,sequence,interleave,headbank
import lab_router
assert all(Path(m.__file__).parent==here for m in (lab_router,sequence,interleave,headbank))
assert scheduler.ScheduledLane is interleave.ScheduledLane
scheduler.ScheduledLane.routes=lab_router.ScheduledLane.routes
from surgery import Surgery
from fused_ops import configure as configure_fused
e.new_ops=configure_fused(plan,e,trace)
surgery=Surgery(plan) if set(plan['variants'])!={'R'} else None
observe=Observe(plan)
trace.observer=observe.end_step
bench=Layout(engine,check,True,policy,p)
bench.cadence=[]
tuner=None
if policy in ('baseline','balanced'):
    from priority import configure,Priority
    configure(p)
    trace.priority=tuner=Priority(bench,trace)
    if opt in ('tuned','lean','bridge'):
        from look import Guide
        tuner.guide=Guide()
        observe.guide=tuner.guide
        if plan.get('series'):observe.prior=dict(tuner.guide.previous)
import budget_layout,priority,window,look,io_layout
assert interleave.Window is window.Window
assert all(Path(m.__file__).parent==here for m in (budget_layout,priority,window,look,io_layout))
io_layout.select(plan['io_mode'])
trace.other['io_policy']=dict(split='split_cpu_shared_stage',wide='continuous_shared_stage')[plan['io_mode']]
if plan.get('scale_views'):
    sys.path.insert(0,str(root/'expert_io'/'fields'))
    import scale_views,cached_pack
    assert 'staging' not in sys.modules
    sys.modules['staging']=cached_pack
parent,_,broker=connect(e,trace,p)
original_heads=stream_heads(e,p)
trace.concurrent=None
if policy=='baseline':
    from dual_streams import Concurrent
    trace.concurrent=Concurrent()
def heads(ops,lane,*args):
    if plan['dispatch']=='pulse':pass
    elif policy=='balanced':trace.concurrent.submit(lane.d)
    elif lane.d==0 and trace.concurrent:trace.concurrent.submit()
    return original_heads(ops,lane,*args)
restore=install(e,trace,heads)
audit=[];win=[];observe.audit=audit
class LongLane(parent):
    def __init__(self,*a):
        super().__init__(*a)
        self.surgery=surgery
        bench.bind(self)
        self.monitor(trace)
        if plan.get('scale_views'):
            assert isinstance(self.readers.inner.engine,cached_pack.Readers)
        if zreader:zreader.bind(self,trace)
        observe.monitor(self)
        self.init_stats()
        self.views={i:(key,n) for i,(key,n,ptr) in self.readers.inner.pieces.items()}
        assert len(self.views)==36
        modes=plan.get('series',plan['layout']*STEPS)
        self.map_modes=modes
        if modes[0]=='G':
            # The preloader has only the original views. No worker is active yet.
            self.readers.inner.pieces.clear()
            self.shelf.catalog.clear()
            bench.population.clear()
            self.reopen(1)
        else:
            trace.other.setdefault('readonly_views',[]).append(dict(step=1,lane=self.d,extra=0,pages=len(self.mapped)))
    def change(self):
        # Access history informs prefetch decisions only.
        assert not self.history and not self.running
    def rebalance(self):
        # This layout gives VRAM to activations. No short-clip GPU expert slots to migrate.
        assert not self.future_slots and not self.dev.index
    def reopen(self,step):
        import ctypes as c
        table=self.readers.inner.pieces
        assert not table and not self.shelf.catalog and not self.running and not self.prefetched
        self.history.clear()
        # Expand *only* immutable intervals on the low side. Replace all slot
        # maps after both workers drained and the old mappings were retired.
        old=len(self.mapped)
        for key,slot in self.mapped.items():
            assert self.host.index.pop(key)==slot
        self.mapped.clear()
        assert len(self.host.index)==len(self.host.data)-224
        extra=64 if self.map_modes[step-1]=='G' else 0
        if extra and (psutil.virtual_memory().available<16*GiB or remaining()<9*GiB):
            extra=0
        for i,(key0,n0) in self.views.items():
            key,n=key0-extra,n0+extra
            assert key%2048>=224 and key%2048+n<=1792 and n<4096
            keys=range(key,key+n)
            assert not any(z in self.host.index for z in keys)
            self.mapped.update({z:self.direct_capacity+j for j,z in enumerate(keys)})
            self.shelf.start(i,key,n,False)
            b=self.shelf.catalog[i][1]
            assert len(b)==4 and all(len(a)==n and a.flags.c_contiguous and not a.flags.writeable for a in b)
            table[i]=(key,n,(c.c_void_p*4)(*(a.ctypes.data for a in b)))
        self.host.index.update(self.mapped)
        assert len(self.mapped)==10368+36*extra
        trace.other.setdefault('readonly_views',[]).append(dict(step=step,lane=self.d,extra=extra,pages=len(self.mapped)))
    def init_stats(self):
        self.io_total={}
        win.append(self.io_total)
        audit.append(self.trace)
    def record_banks(self,step):
        assert not self.dev.index and not len(self.dev.data) and not self.prefetched
        assert len(self.host.index)==len(self.host.data)-224+len(self.mapped)
    def kick(self,i):
        if tuner is not None:
            if 2<=self.layer<37 and i==self.layer+1:return
            tuner.plan(self,i)
        super().kick(i)
    def begin_after_join(self,i):
        tuner.plan(self,i)
        super().kick(i)
    def order_tiles(self,tiles):
        order=super().order_tiles(tiles)
        return sorted(order,key=lambda v:v.ordinal)
e.ScheduledLane=LongLane
def counters():
    return psutil.disk_io_counters(nowrap=False)._asdict()
def diff(start):
    b=counters()
    return {k:b[k]-v for k,v in start.items()}
phase_state=[-1,'pre']
def phase(i,name):phase_state[:]=i,name
def progress(n):struct.pack_into('=Id',status,0,n,time.perf_counter()-t0)
attention,layers=schedule.install(e,trace,check,phase,progress,policy)
if policy in ('baseline','balanced'):
    grid=torch.linspace(1.,0.,plan['steps']+1,device='cpu')
    comparison=dict(checked=True,coefficients={k:(shift*grid/(1+(shift-1)*grid))[:2].tolist()
                           for k,shift in [('video',plan['video_shift']),('audio',plan['audio_shift'])]})
# Verify both guarded source replacements before preparing weights.

base_sample=e.sm.sample
def sample(*args,**kwargs):
    assert args[7:9]==(STEPS,engine.seed)
    with lora.active():return base_sample(*args,**kwargs)
e.sm.sample=sample
def sig(q):
    return {(v['lane'],v['layer']):v['routes'] for v in q['timeline']['lanes']}
@torch.inference_mode()
def run():
    global lora,t0
    t=time.perf_counter()
    pages=Tracker()
    if plan.get('retire_views'):
        if plan['dispatch']=='pulse':
            from reclaim import Deferred as Retire
        else:
            from retire_views import Retire
        assert plan['execute_steps']==STEPS and policy=='balanced'
        trace.retire=Retire(bench,trace,pages)
        if plan['dispatch']=='pulse':trace.retire.wrap(attention)
    cache={}
    lora=Adapter(e,1.)
    if hasattr(trace,'fusion'):lora.attention=trace.fusion.attention
    for j,path in enumerate(engine.src.files):
        check()
        if remaining()<16*GiB:raise MemoryError('dense CPU reserve')
        mem=Memory()
        fields={w.replace('layers.0.',f'layers.{j-1}.') for w in e.FIELDS} if j-1 in engine.src.offsets else set()
        load_dense(path,j,fields,mem,torch)
        cache[path]=mem
    engine.src.ram=sum(v.size for v in cache.values())
    assert engine.src.ram==10207106176
    engine.src.open=lambda path,**kw:cache[path]
    start_disk=counters()
    bench.prepare()
    if plan.get('scale_views'):
        mark=counters()
        record=scale_views.mount(engine.src,range(2,38),check)
        assert plan['io_mode']=='wide'
        record.update(scale_views.warm(check,bench))
        record['system_disk']=diff(mark)
        trace.other['scale_views']=record
    bench.stat['system_disk']=diff(start_disk)
    if policy=='balanced':
        # Charge the two graph workspaces to the activation budget after
        # the original 14 GiB idle-card check, before the sampling clock.
        if plan['dispatch']=='pulse':
            from coordinated import Shared as Balanced
            if plan.get('p0_modes'):
                import pulses
                assert Path(pulses.__file__).parent==here
        else:
            from lanes import Balanced
        check()
        trace.concurrent=Balanced(e.s,trace)
        if e.new_ops:
            import lanes
            assert Path(lanes.__file__).parent==here
        assert all(torch.cuda.mem_get_info(d)[0] > 13*GiB for d in (0,1))
        if plan['treatment']!='dense':
            from prime import prime
            check()
            prime(attention.fn)
            assert all(torch.cuda.mem_get_info(d)[0] > 13*GiB for d in (0,1))
    if opt=='bridge':
        from bridge import Bridge
        trace.bridge=Bridge(e.s,*trace.staging,trace)
        modes=set(plan.get('series',plan['layout']))
        if modes & set('DEFG'):
            from duplex import Duplex
            assert plan['dispatch']=='pulse'
            trace.pipe=Duplex(depth=3,chunk=16)
            if set(plan.get('study','')) & set('OQIJRH'):
                from wire import Wire
                trace.pipe.codec=Wire()
            torch.cuda.set_device(0)
            if set(plan.get('study','')) & set('SXABCTUPVLMNK'):
                from local_query import Stripe
                trace.pipe.stripe=Stripe()
            if set(plan.get('study','')) & set('ABCTUPVLMNK'):
                from query_balance import Balance
                trace.pipe.balance=Balance()
                if 'gqa_variant' in plan:
                    from switch_gqa import enable
                    enable(trace.pipe.balance,plan['gqa_variant'],trace,plan.get('kv_policy'))
            torch.cuda.set_device(0)
            trace.other['pinned_ring_B']=trace.pipe.pinned
        if modes & set('CDEFG'):
            from row_attention import RowAttention
            if e.new_ops:
                import row_attention
                assert Path(row_attention.__file__).parent==here
            cfg=engine.cfg.arch_config
            # FourierRope uses hidden_size / Q heads for the bands, not head_dim.
            width=2*(4 if cfg.use_multimodal_rope else 3)*((cfg.hidden_size//cfg.num_heads_q)//8)
            assert width in (96,128)
            trace.fusion.twin=RowAttention(trace,attention,width)
    if plan.get('qgroup'):
        import p1_runtime
        verify_resident=p1_runtime.enable(trace,attention,bench,engine)
    engine.host=bench.capacity*2
    meta,buf=sys.stdin.buffer.read().split(b'\n',1)
    meta=json.loads(meta)
    assert meta['sha256']==hashlib.sha256(buf).hexdigest() and meta['tokens']==TEXT
    features=torch.frombuffer(bytearray(buf),dtype=torch.float32).reshape(TEXT,5120)
    from touch_views import fill
    check()
    bench.stat['second_touch']=fill(bench,True) if tuner is None else dict(deferred=True)
    assert bench.signature()==bench.version and remaining()>20*GiB
    prep=time.perf_counter()-t
    from worker_log import sampled
    p0=pages.peek();d0=counters()
    t0=time.perf_counter()
    observe.start(t0,counters,pages,progress,status,comparison)
    progress(0)
    try:
        with sampled(trace):
            v,a,r=engine.infer(features,*plan['shape'],steps=STEPS,interrupt=check)
        guard_wall=time.perf_counter()-t0
        if plan.get('qgroup'):verify_resident()
        progress(40*STEPS+1)
        observe.deliver(v,a,tag)
        disk=diff(d0)
        paging=pages.delta(p0)
    except BaseException:
        raise
    finally:
        if trace.concurrent:trace.concurrent.close()
        if hasattr(trace.retire,'close'):trace.retire.close()
        if tuner:tuner.close()
        engine.release()
        restore()
        broker.close()
        if zreader:zreader.close()
        if plan.get('scale_views'):scale_views.unmount()
        pages.close()
    lora_info=lora.summary(STEPS,N)
    lora.close()
    timeline=trace.finish()
    if policy in ('baseline','balanced'):
        timeline['other']['core_seconds']=attention.fn.times()
    timeline['broker']=broker.summary()
    assert len(timeline['lanes'])==72*STEPS and len(timeline['joins'])==36*STEPS and len(timeline['layer_sync'])==40*STEPS
    assert len(layers)==r['layers']==40*STEPS and len(r['steps'])==STEPS and len(audit)==2 and all(len(rows)==36*STEPS for rows in audit)
    assert all(w['read_bytes']==l['returned_bytes'] and w['read_pages']==l['disk_pages'] for w,l in zip(win,r['lanes']))
    assert r['io']['write_count']==r['io']['write_bytes']==0 and bench.stat['write_bytes']==0,(r['io'],bench.stat['write_bytes'])
    assert all(d['heads']==288*STEPS for d in r['lanes'])
    assert tuple(v.shape)==VSHAPE and tuple(a.shape)==ASHAPE
    assert torch.isfinite(v).all() and torch.isfinite(a).all() and v.std()>0 and a.std()>0
    assert bench.signature()==bench.version
    times=torch.linspace(1.,0.,7,device='cpu')
    r.update(schedule=6,interval=([0,1] if plan.get('series') else [0,STEPS]),replay=plan.get('series'),coefficients={k:(shift*times/(1+(shift-1)*times)).tolist()
        for k,shift in [('video',7),('audio',3)]},plan=plan,mode=mode,policy=policy,seed=engine.seed,text=meta,
        flash=attention.summary(),lora=lora_info,prep_s=prep,sampling_with_guard_s=guard_wall,preload=bench.final(),
        win=win,layer_io=audit,timeline=timeline,phases=layers,paging=paging,system_disk=disk,budget_trace=bench.budgets,
        cadence=bench.cadence,checked=True)
    assert len(sig(r))==72 and r['flash']['calls']==40*STEPS and all(u['tokens']==N for u in r['steps'])
    r.update(attention_detail=getattr(attention.fn,'detail',[]),attention_host=getattr(attention.fn,'host',[]),prime=getattr(attention.fn,'warmup',None),
             widths=attention.widths,checkpoints=observe.results,expert_counts=observe.counts)
    assert len(observe.results)==STEPS and len(observe.counts)==72*STEPS
    assert hashlib.sha256(meta.pop('prompt').encode('utf8')).hexdigest()==plan['prompt_sha256'] and comparison['checked']
    if hasattr(trace,'fusion'):assert trace.fusion.calls==36*STEPS
    if plan['treatment']!='dense':
        assert len(r['attention_detail'])==160*STEPS and len(r['attention_host'])==160*STEPS
        if plan.get('recipe'):
            from dynamic import verify_detail
            verify_detail(r['attention_detail'],plan['recipe'],plan['cut'],attention.fn.records)
        else:raise AssertionError('Missing sparse policy')
    assert all(r[k]['hash']==observe.results[-1][k] for k in ('video','audio'))
    assert len(timeline['other']['release_views'])==40*STEPS and not any(u['views_live'] for u in timeline['other']['release_views'])
    from receipt import save
    save(out/'dual.json',r,'dual')

run()
