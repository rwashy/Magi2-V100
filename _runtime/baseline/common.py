import os,sys,json,time,hashlib,inspect,contextlib
from pathlib import Path
from time import perf_counter as clock
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'model'
NATIVE=ROOT.parent/'native'
sys.path[:0]=[str(ROOT),str(BASE),str(BASE/'wrapper')]
sys.modules['triton']=None
FMT="convrot_w4a4"
import torch
import torch.nn.functional as F
import psutil
import backend
backend.__path__.append(str(ROOT/'backend'))
from backend import sampler as sm,stream as s,weights as w,attention as att,magi2 as m
from backend.magi2_config import load_config
from pager import Lane, PAGE, BATCH, Slots, layout, MiB, FIELDS
from safetensors import safe_open
cfgfile=BASE/'official/configs/magi2.json'
torch.set_num_threads(4)
proc=psutil.Process()
from gpu_guard import guard as device_guard
def guard(devs,initial=False):
    for d in devs:
        device_guard(d,initial)
def init(devs,seed=7891):
    for _ in range(2):guard(devs,True);time.sleep(.25)
    assert len(devs)==torch.cuda.device_count()
    for d in range(len(devs)):
        assert torch.cuda.get_device_capability(d)==(7,0)
        torch.cuda.set_per_process_memory_fraction(.76,d)
    torch.cuda.set_device(0)
    torch.manual_seed(seed)
    assert psutil.virtual_memory().available>12*1024**3
def sync():
    for i in range(torch.cuda.device_count()):torch.cuda.synchronize(i)
def delta_io(i):
    j=proc.io_counters()
    return {k:getattr(j,k)-getattr(i,k) for k in ('read_count','read_bytes','write_count','write_bytes')}
def err(a,b):
    a,b=a.float(),b.float()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return dict(rel=float((a-b).norm()/b.norm().clamp_min(1e-20)),maximum=float((a-b).abs().max()),equal=torch.equal(a,b))
def timed(fn,n=1):
    sync();t=clock()
    for _ in range(n):y=fn()
    sync()
    return y,(clock()-t)*1000/n
def load_flash():
    torch.ops.load_library(str(next(NATIVE.glob('comfy_v100_flash_attn_cuda*.pyd'))))
def flash(q,k,v,sinks,valid,**kw):
    # Noncausal varlen with the returned log normalizer. Sink has zero value.
    n,H,D=q.shape
    assert D==128 and q.dtype==torch.float16
    cu=torch.tensor([0,valid],dtype=torch.int32,device=q.device)
    op=torch.ops.comfy_v100_flash_attn_cuda.varlen_fwd
    y=torch.zeros_like(q)
    r=H//k.shape[1]
    for h in range(0,H,min(16,H)):
        sl=slice(h,h+min(16,H))
        kv=slice(h//r,(h+min(16,H))//r)
        a,b,c=q[:valid,sl].contiguous(),k[:valid,kv].contiguous(),v[:valid,kv].contiguous()
        out,lse,*_=op(a,b,c,None,cu,cu,None,None,None,None,valid,valid,0.,D**-.5,False,False,-1,-1,0.,False,1,None)
        mass=(lse.reshape(-1,lse.shape[-1])[:,:valid].T-sinks[sl]).sigmoid()
        y[:valid,sl].copy_(out.float()*mass[...,None])
    return y
def tiled(q,k,v,sinks,valid,**kw):
    dst=torch.zeros_like(q)
    att._tiled(q[:valid],k[:valid],v[:valid],sinks,dst[:valid])
    return dst
