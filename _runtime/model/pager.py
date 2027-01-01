"""Read-only Windows expert store. One reader per lane, no writable mappings."""
import ctypes as C
from ctypes import wintypes as W
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as clock
import torch


K=C.WinDLL('kernel32',use_last_error=True)
K.CreateFileW.argtypes=[W.LPCWSTR,W.DWORD,W.DWORD,C.c_void_p,W.DWORD,W.DWORD,W.HANDLE]
K.CreateFileW.restype=W.HANDLE
K.SetFilePointerEx.argtypes=[W.HANDLE,C.c_longlong,C.c_void_p,W.DWORD]
K.ReadFile.argtypes=[W.HANDLE,C.c_void_p,W.DWORD,C.POINTER(W.DWORD),C.c_void_p]
K.CloseHandle.argtypes=[W.HANDLE]
BASE='block.layers.0.mlp.moe_mlp.'
FIELDS=[BASE+n+'.'+k for n in ['W_gate_up','W_down'] for k in ['weight','weight_scale']]
SIZES=(1048576,16384,524288,2048)
PAGE=sum(SIZES)
BATCH=8
MiB=1024**2

def layout(raw):
    g,gs,d,ds=raw.split(SIZES,-1)
    return ([g.view(torch.int8).view(-1,4096,256),gs.view(torch.float32).view(-1,4096)],
            [d.view(torch.int8).view(-1,512,1024),ds.view(torch.float32).view(-1,512)])

class Disk:
    def __init__(self,*args):raise TypeError("Use RealDisk")

    def fetch(self,first,target):
        count=len(target)
        assert 1<=count<=BATCH and 0<=first<=128-count
        t=clock()
        cur=0
        for base,n in zip(self.starts,SIZES):
            offset=base+n*first
            skip=offset%4096 if self.direct else 0
            size=((n*count+skip+4095)&~4095) if self.direct else n*count
            actual=W.DWORD()
            if not K.SetFilePointerEx(self.fd,offset-skip,None,0): raise C.WinError(C.get_last_error())
            if not K.ReadFile(self.fd,self.align,size,C.byref(actual),None): raise C.WinError(C.get_last_error())
            if actual.value!=size: raise EOFError(actual.value)
            self.stats['ReadFile']+=1
            self.stats['returned_bytes']+=actual.value
            for j in range(count):
                C.memmove(target.data_ptr()+j*PAGE+cur,self.align+skip+j*n,n)
            cur+=n
        self.stats['payload_bytes']+=PAGE*count
        self.stats['disk_pages']+=count
        self.stats['read_and_pack_s']+=clock()-t

    def close(self):
        if self.fd is not None: K.CloseHandle(self.fd); self.fd=None

class Slots:
    """Preallocated fixed-prefix admission, or bounded LRU. Each slot contains one packed expert."""
    def __init__(self,capacity,device,policy,stats,prefix):
        self.data=torch.empty(capacity,PAGE,dtype=torch.uint8,device=device)
        self.index=OrderedDict()
        self.policy=policy
        self.stats=stats
        self.prefix=prefix

    def find(self,key):
        idx=self.index.get(key)
        if idx is not None:
            self.index.move_to_end(key)
            self.stats[self.prefix+'_hits']+=1
        return idx

    def put(self,key,src):
        idx=len(self.index)
        if idx==len(self.data):
            if not idx or self.policy=='fixed': return
            _,idx=self.index.popitem(last=False)
            self.stats[self.prefix+'_evict']+=1
        self.index[key]=idx
        self.data[idx].copy_(src)
        self.stats[self.prefix+'_peak_bytes']=len(self.index)*PAGE

class Lane:
    def __init__(self,device,ram,gpu,policy='lru',prefetch=True,direct=False,coalesce=True):
        self.device=torch.device(device)
        self.cuda=self.device.type=='cuda'
        self.prefetch=prefetch
        self.coalesce=coalesce
        self.stats=Counter()
        self.disk=None
        self.pool=ThreadPoolExecutor(1) if prefetch else None
        self.host=Slots(ram,'cpu',policy,self.stats,'ram')
        self.dev=Slots(gpu,self.device,policy,self.stats,'gpu')
        self.hostbuf=torch.empty(2,BATCH,PAGE,dtype=torch.uint8,pin_memory=self.cuda)
        self.devbuf=torch.empty_like(self.hostbuf,device=device) if self.cuda else self.hostbuf
        if self.cuda:
            self.stream=torch.cuda.Stream(device=device)
            self.stream.wait_stream(torch.cuda.current_stream(device))
        self.done=[None,None]
        self.sent=[None,None]
        self.step=0
        self.gpu_prefix=gpu if self.cuda and policy=='fixed' else 0

    @torch.inference_mode()
    def fill(self,slot,missing,admit_after):
        # A slot can be rewritten by CPU as soon as its last DMA has finished.
        if self.sent[slot] is not None: self.sent[slot].synchronize()
        dst=self.hostbuf[slot]
        pending=[]
        for pos,key in missing:
            idx=self.host.find(key)
            if idx is None: pending.append((pos,key))
            else: dst[pos].copy_(self.host.data[idx])
        while pending:
            pos,key=pending.pop(0)
            keys=[key]
            while (self.coalesce and pending and pending[0][0]==pos+len(keys)
                   and pending[0][1]==key+len(keys) and key%128+len(keys)<128):
                keys.append(pending.pop(0)[1])
            self.disk.fetch(key%128,dst[pos:pos+len(keys)])
            for j,k in enumerate(keys):
                if pos+j>=admit_after: self.host.put(k,dst[pos+j])

    def prepare(self,keys):
        slot=self.step%2
        self.step+=1
        self.stats['requests']+=len(keys)
        hits=[]; missing=[]
        for pos,key in enumerate(keys):
            idx=self.dev.find(key)
            if idx is None: missing.append((pos,key))
            else: hits.append((pos,idx))
        # First-fill fixed VRAM entries need no duplicate host slot.
        remain=max(0,self.gpu_prefix-len(self.dev.index))
        after=missing[remain-1][0]+1 if 0<remain<=len(missing) else (len(keys) if remain else 0)
        if self.pool: job=self.pool.submit(self.fill,slot,missing,after)
        else: self.fill(slot,missing,after); job=None
        return slot,keys,hits,missing,job

    def batches(self,groups):
        it=iter(groups)
        cur=self.prepare(next(it))
        for nxt in (*list(it),None):
            slot,keys,hits,missing,job=cur
            t=clock()
            if job: job.result()
            self.stats['wait_worker_s']+=clock()-t
            dst=self.devbuf[slot,:len(keys)]
            if self.cuda:
                with torch.cuda.device(self.device),torch.cuda.stream(self.stream):
                    if self.done[slot] is not None: self.stream.wait_event(self.done[slot])
                    for pos,idx in hits: dst[pos].copy_(self.dev.data[idx])
                    if len(missing)==len(keys):
                        dst.copy_(self.hostbuf[slot,:len(keys)],non_blocking=True)
                    else:
                        for pos,_ in missing: dst[pos].copy_(self.hostbuf[slot,pos],non_blocking=True)
                    self.sent[slot]=self.stream.record_event()
                    for pos,key in missing: self.dev.put(key,dst[pos])
                    ready=self.stream.record_event()
                self.stats['h2d_bytes']+=PAGE*len(missing)
                torch.cuda.current_stream(self.device).wait_event(ready)
            else:
                assert not hits
            if nxt and self.pool: cur=self.prepare(nxt)
            yield keys,dst
            if self.cuda:
                self.done[slot]=torch.cuda.current_stream(self.device).record_event()
                if not self.pool: self.done[slot].synchronize()
            if nxt and not self.pool: cur=self.prepare(nxt)

    def close(self):
        if self.pool: self.pool.shutdown()
        if self.cuda: torch.cuda.synchronize(self.device)
        self.disk.close()
