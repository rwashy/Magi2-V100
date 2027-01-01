"""One real CUDA lane. Never import the two-device controller in this process."""
import hashlib, json, mmap, os, struct, subprocess, sys, time, uuid
from pathlib import Path
from math import prod
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
from contract import ROOT,ENGINE,RUNS,LORA,require
PY=[sys.executable,"-B","-s","-X","utf8","-u"]
clock=time.perf_counter

def plan_for(req,steps=6):
    from geometry import dimensions
    from prompt_length import rows
    require(req.mode=="single" and steps in (1,6),"Invalid single-card request")
    p=dict(shape=req.shape,steps=6,execute_steps=steps,seeds=[req.seed],strength=1.,
           sampler="euler",video_shift=7,audio_shift=3,lora_sha256=LORA,
           profile="single",layout="single",executor="single",devices=[0],
           text_count=rows(req.prompt),prompt_sha256=req.sha,ram=54,mapped_pages=384,
           variants=("R" if req.dense else "H")*steps,budget_bp=req.attention*100,cut=req.attention*100,
           recipe="full" if req.dense else "floor",treatment="dense" if req.dense else "fine",
           experiment="control" if req.dense else "both",qgroup=None if req.dense else ["f190"]*steps,
           fused=[] if req.dense else ["route"])
    p["geometry"]=vars(dimensions(p))
    # Leave room for activations and the largest expert group on the only device.
    p["vram"]=min(8,max(0,int(9-p["geometry"]["N"]*0.00011)))
    if steps==6:req.match(p)
    return p

def card_guard(physical,initial=False):
    from gpu_guard import guard
    return guard(physical,initial)

def choose_card(count,guard=card_guard):
    # Query GPU 1 only if a two-card host has a busy GPU 0.
    for device in range(min(2,count)):
        try:return device,guard(device,True)
        except RuntimeError:continue
    raise RuntimeError("单卡模式需要一张空闲的 V100，请稍后重试。")

def run(req,name,argv,steps=6):
    import pynvml as nv
    from encode_api import Encoder
    t=clock()
    nv.nvmlInit()
    physical,card=choose_card(nv.nvmlDeviceGetCount())
    p=plan_for(req,steps)
    p["devices"]=[physical]
    if steps==6:req.match(p)
    folder=RUNS/name
    folder.mkdir(parents=True,exist_ok=False)
    tag="MAGI2Single"+uuid.uuid4().hex
    size=4096+4*sum(prod(p["geometry"][key]) for key in ("ASHAPE","VSHAPE"))
    env={**os.environ,"CUDA_VISIBLE_DEVICES":str(physical),"CUDA_DEVICE_ORDER":"PCI_BUS_ID","CUDA_CACHE_DISABLE":"1"}
    with mmap.mmap(-1,size,tagname=tag+"final") as bank,mmap.mmap(-1,128,tagname=tag) as status:
        cmd=[*PY,str(HERE/"single.py"),"infer",tag,name,json.dumps(p)]
        with subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.PIPE) as child:
            with child.stdin:
                encoder=Encoder(limit_mib=0)
                try:
                    raw,hit=encoder.raw(req.prompt)
                finally:
                    encoder.clear()
                head,buf=raw.split(b"\n",1)
                meta=json.loads(head)
                require(meta["tokens"]==p["text_count"] and meta["prompt"]==req.prompt and
                        meta["sha256"]==hashlib.sha256(buf).hexdigest(),"Text feature mismatch")
                text_s=clock()-t
                child.stdin.write(raw)
            last=0
            while child.poll() is None:
                done=struct.unpack_from("=I",status)[0]
                if done>last:
                    print("single layers",done,flush=True)
                    last=done
                time.sleep(.55)
            require(child.returncode==0,"Single-card inference failed")
        row=dict(args=argv,hit=hit,text_sha=meta["sha256"],prompt_sha=req.sha)
        if steps==6:
            require(bank[:5]==b"READY","Missing final latents")
            for _ in range(30):
                try:card_guard(physical,True);break
                except RuntimeError:time.sleep(.25)
            card_guard(physical,True)
            subprocess.run([*PY,str(ENGINE/"bounded.py"),tag,name,"--primary-output","--single"]+(["--gpu1"] if physical else []),cwd=ROOT,env=env,check=True)
        row["request_s"]=clock()-t
        (folder/"session.json").write_text(json.dumps(row,indent=2),"utf8")

def infer(tag,name,plan):
    import pynvml as nv
    nv.nvmlInit()
    assert __debug__ and plan["devices"] in ([0],[1])
    physical,=plan["devices"]
    def check():card_guard(physical)
    check()
    sys.path[:0]=[str(ROOT/x) for x in ("","stream_ops","gemm",
        "prefill_ops","mapping","pipeline","dma_ops","striped",
        "prefetch","av","paging_ops","lora","attention")]
    import geometry
    g=geometry.configure(plan)
    from candidate import Runtime
    from mapped import load_dense
    seed,=plan["seeds"]
    engine=Runtime(Path(os.environ['MAGI_AV_MODEL']),devices=(physical,),ram_gib=plan["ram"],vram_gib=plan["vram"],seed=seed)
    e=engine.e
    torch=e.torch
    assert torch.cuda.device_count()==1 and e.sm.lengths(*plan["shape"][2:])==(g.VSHAPE[1],g.AUDIO)
    import ctypes as ct
    addr=ct.create_string_buffer(32)
    assert ct.WinDLL("nvcuda").cuDeviceGetPCIBusId(addr,len(addr),0)==0
    assert int(addr.value.decode().split(":")[-2],16)==nv.nvmlDeviceGetPciInfo(nv.nvmlDeviceGetHandleByIndex(physical)).bus
    from adapter import Adapter,SHA
    assert SHA==LORA and engine.cfg.evaluation_config.shift==7 and engine.cfg.evaluation_config.audio_shift==3
    from queue2 import Resident,QueuedLane
    from storage import Memory
    import scheduler
    from scheduler import remaining
    sys.path[:0]=[str(ENGINE)]+[str(ROOT/x) for x in ("attention","wide_ops","transfer",
        "residency","broker_ops","projection","projection_ops")]
    from sequence import Observe,sha
    import schedule,lab_router

    from fused_projection import Projections
    from dispatch import LongProjection
    from wide import Wide
    from exact import Core
    e.grouped=LongProjection(Projections(e,algo=1))
    e.new_ops=None
    dense=plan["recipe"]=="full"
    surgery=None
    if dense:
        op=Core(Wide(),"bm128")
    else:
        from integration import Sparse
        from surgery import Surgery
        from p1_runtime import admit
        from dynamic import verify_detail
        import fused_ops
        surgery=Surgery(plan)
        fused_ops.current=fused_ops.Fusion()
        fused_ops.current.enabled={"route"}
        fused_ops.current.stats=[e.Counter()]
        op=Sparse(Wide(),"fine")
        op.mapping=[physical]
        op.recipe="floor"
        op.cut=plan["cut"]
        fn,code,_=admit("f190")
        work=torch.empty(16*g.ROWS,device="cuda:0",dtype=torch.int32)
        op.call=lambda *args:fn(*args[:7],g.N,*args[8:],code,work.data_ptr())
    def attention(q,k,v,sinks,valid,**kw):
        assert valid==g.N and q.shape==(g.N,64,128) and k.shape==v.shape==(g.N,8,128)
        for h in (32,48,0,16):
            sl=slice(h,h+16)
            kv=slice(h//8,h//8+2)
            op.group(q[:,sl],k[:,kv],v[:,kv],sinks[sl],q[:,sl])
        return q
    e.flash=attention
    resident=Resident(engine,check,plan["mapped_pages"])
    counts=[]
    win=[]
    budget=[]
    scheduler.ScheduledLane.routes=lab_router.ScheduledLane.routes
    if g.N>65536:
        torch.cuda.set_per_process_memory_fraction(.90,0)
    class Lane(QueuedLane):
        def __init__(self,*args):
            super().__init__(*args)
            self.surgery=surgery
            self.io_total={}
            win.append(self.io_total)
            resident.bind(self)
        def routes(self,*args):
            # Consume lazily. Each yielded head drains its scheduled DMA slots.
            traced=[None]*16
            for row in super().routes(*args):
                traced[row[0]]=row[-1]
                yield row
            assert all(traced)
            counts.append([self.rounds,self.layer,0,traced])
        def budget(self,forced=False):
            free=torch.cuda.mem_get_info(0)[0]
            before=len(self.dev.data)
            trim=not forced and before and free<4*2**30 and torch.cuda.memory_reserved()>torch.cuda.memory_allocated()
            if trim:torch.cuda.empty_cache()
            super().budget(forced)
            budget.append((before,len(self.dev.data),bool(trim),forced))
    e.ScheduledLane=Lane
    checkpoints=[]
    original=e.Model._run_layers
    def counted(self,*args):
        nonlocal done
        advance=self.on_layer
        def tick():
            nonlocal done
            advance()
            done+=1
            struct.pack_into("=Id",status,0,done,clock()-start)
        self.on_layer=tick
        try:return original(self,*args)
        finally:self.on_layer=advance
    def checkpoint(i,video,audio,elapsed,vt,at):
        assert len(counts)==36*(i+1)
        checkpoints.append(dict(step=i+1,elapsed=elapsed,vt=vt[i:i+2].tolist(),at=at[i:i+2].tolist(),
            video=sha(video.cpu().numpy().tobytes()),audio=sha(audio.cpu().numpy().tobytes())))
    e.Model._run_layers=counted
    e.Session.observer=staticmethod(checkpoint)
    sample=e.sm.sample
    def with_lora(*args,**kwargs):
        with adapter.active():return sample(*args,**kwargs)
    e.sm.sample=with_lora
    import io,contextlib
    with torch.inference_mode(),mmap.mmap(-1,128,tagname=tag) as status:
        adapter=Adapter(e,1.)
        cache={}
        for j,path in enumerate(engine.src.files):
            check()
            if remaining()<16*2**30:raise MemoryError("Low Windows physical or commit reserve")
            mem=Memory()
            fields={w.replace("layers.0.",f"layers.{j-1}.") for w in e.FIELDS} if j-1 in engine.src.offsets else set()
            load_dense(path,j,fields,mem,torch)
            cache[path]=mem
        engine.src.ram=sum(v.size for v in cache.values())
        assert engine.src.ram==10207106176
        engine.src.open=lambda path,**kw:cache[path]
        resident.prepare()
        engine.host=resident.capacity
        line,buf=sys.stdin.buffer.read().split(b"\n",1)
        meta=json.loads(line)
        assert meta["sha256"]==sha(buf) and sha(meta["prompt"].encode("utf8"))==plan["prompt_sha256"]
        features=torch.frombuffer(bytearray(buf),dtype=torch.float32).reshape(g.TEXT,5120)
        done=0
        start=clock()
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            v,a,r=engine.infer(features,*plan["shape"],steps=g.STEPS,interrupt=check)
        engine.release()
        timing=op.times()
        if not dense:verify_detail(op.detail,op.recipe,op.cut,op.records)
        assert done==r["layers"]==40*g.STEPS and len(timing)==160*g.STEPS
        assert len(checkpoints)==g.STEPS and r["io"]["write_bytes"]==0 and len(r["lanes"])==1
        assert v.shape==g.VSHAPE and a.shape==g.ASHAPE and torch.isfinite(v).all() and torch.isfinite(a).all()
        assert resident.version==resident.signature()
        assert all(checkpoints[-1][k]==r[k]["hash"] for k in ("video","audio"))
        meta.pop("prompt")
        r.update(plan=plan,checked=True,text=meta,seed=engine.seed,interval=[0,g.STEPS],expert_counts=counts,
                 checkpoints=checkpoints,core_calls=len(timing),budget_trace=budget,win=win,
                 preload=resident.final(),lora=adapter.summary(g.STEPS,g.N),
                 route_fusion={} if dense else dict(fused_ops.current.stats[0]))
        adapter.close()
        if g.STEPS==6:Observe(plan).deliver(v,a,tag)
        from receipt import save
        save(RUNS/name/"single.json",r,"single")

if __name__=="__main__":
    infer(sys.argv[2],sys.argv[3],json.loads(sys.argv[4]))
