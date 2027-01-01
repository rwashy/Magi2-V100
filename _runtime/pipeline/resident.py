"""Prestage immutable expert pages on the CPU while text is being encoded.
No token IDs, route weights, or generated states are predicted. No spill.
"""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as clock
from collections import Counter
from pathlib import Path
import psutil,os
from overlap import Readers,PAGE
from scheduler import arena,remaining,GiB
from lane import RingLane
import torch

def quotas(capacity,H):
    # The late-middle blocks previously showed higher layer-wide coverage.
    # Use a fixed layer prior, no prompt-dependent masks or oracle routes.
    bands=[5 if 13<=i<=34 else 3 for i in range(2,38)]
    base=total=0
    for i,w in enumerate(bands,2):
        total+=w
        stop=min(capacity*total//sum(bands),base+H*256)
        yield i,stop-base
        base=stop
    if base!=capacity:raise ValueError('requested too many pages')

def ranges(d,nd,capacity):
    H=16//nd
    # Spread whole hot heads throughout the lane to leave a long cold train.
    for i,n in quotas(capacity,H):
        count=(n+255)//256
        heads=[(k+1)*H//count-1 for k in range(count)]
        for j,h in enumerate(heads):
            first=(d*H+h)*256
            yield i, list(range(first,first+min(n-j*256,256)))

class Resident:
    def __init__(self,engine,check):
        self.src=engine.src
        self.device_count=nd=len(engine.devices)
        self.keys=[{} for _ in range(nd)]
        self.used=[set() for _ in range(nd)]
        self.ptrs=[]
        self.stat={}
        self.check=check
        self.desired=engine.host//nd
        self.version=self.signature()
    def signature(self):
        return tuple((str(p),s.st_ino,s.st_size,s.st_mtime_ns) for p in self.src.files for s in [Path(p).stat()])
    def prepare(self):
        proc=psutil.Process()
        t=clock()
        nd=self.device_count
        # Keep ample room for CUDA allocations, staging, and the other CPU process.
        n=min(self.desired,max(0,(remaining()-25*GiB)//(nd*PAGE)))
        if arena.slabs:raise RuntimeError('Expected an empty private arena')
        self.capacity=n
        readers=Readers(self.src,depth=6,mib=8)
        low=remaining()
        if n<=0:raise MemoryError('insufficient physical or commit reserve')
        try:
            for d in range(nd):
                slab=torch.empty(n,PAGE,dtype=torch.uint8,device='cpu')
                arena.slabs[d]=slab
                self.ptrs.append(slab.data_ptr())
            jobs=[]
            for d in range(nd):
                keys=self.keys[d]
                for i,ids in ranges(d,nd,n):
                    for j in range(0,len(ids),64):
                        batch=ids[j:j+64]
                        addr=self.ptrs[d]+len(keys)*PAGE
                        for k in batch:
                            assert i*4096+k not in keys
                            keys[i*4096+k]=len(keys)
                        assert len(keys)<=n
                        jobs.append((i,batch,addr))
                assert len(keys)==n
            jobs.sort(key=lambda a:(a[0],a[1][0]))
            def fill(task):
                i,batch,addr=task
                cold=[-1]*len(batch)
                return readers.read(i,addr,None,0,batch,cold,cold,None)
            io0=proc.io_counters()
            with ThreadPoolExecutor(3) as pool:
                for j in range(0,len(jobs),48):
                    self.check()
                    low=min(low,remaining())
                    if low<14*GiB:raise MemoryError('preload reserve')
                    list(pool.map(fill,jobs[j:j+48]))
            io1=proc.io_counters()
            assert io1.write_bytes==io0.write_bytes
            self.stat=dict(readers.stats(),seconds=clock()-t,pages=n*nd,commit_or_free_min=low,
                           process_read=io1.read_bytes-io0.read_bytes,write_bytes=io1.write_bytes-io0.write_bytes)
            assert self.stat['read_pages']==n*nd and self.signature()==self.version
        except BaseException:
            arena.release()
            raise
        finally:readers.close()
    def bind(self,lane):
        d=lane.d
        if len(lane.host.data)!=self.capacity or lane.host.data.data_ptr()!=self.ptrs[d]:
            raise RuntimeError('prepared storage changed before use')
        lane.host.index.update(self.keys[d])
        lane.used=self.used[d]
    def final(self):
        return dict(self.stat,used_once_or_more=sum(map(len,self.used)),unused=self.stat['pages']-sum(map(len,self.used)))

class PreparedLane(RingLane):
    def plan(self,rows,H,E):
        # Each slot is unique. Admission to the GPU occurs only for real demand.
        before=self.layer*4096+self.d*H*E
        assert E==256 and 2<=self.layer<=37
        gpu=self.dev.index;ram=self.host.index
        heads=[]
        for h,_,_,_,counts in rows:
            ids=[before+h*E+j for j,n in enumerate(counts) if n]
            score=sum(min(n,8) for n in counts)
            heads.append((score,ids))
        additions={}
        if self.rounds==1:
            stop_g=len(self.dev.data)*(self.layer-1)//36
            for _,keys in sorted(heads,key=lambda z:-z[0]):
                for k in keys:
                    if len(gpu)>=stop_g:break
                    if k not in ram:
                        additions[k]=len(gpu)
                        gpu[k]=len(gpu)
        self.stats['ram_peak_bytes']=max(self.stats['ram_peak_bytes'],len(ram)*PAGE)
        self.stats['gpu_peak_bytes']=max(self.stats['gpu_peak_bytes'],len(gpu)*PAGE)
        for _,keys in heads:
            for j in range(0,len(keys),32):
                part=keys[j:j+32]
                origin=[];hits=[];put=[]
                for pos,k in enumerate(part):
                    idx=-1
                    if k in additions:put.append((pos,additions[k]))
                    elif k in gpu:
                        hits.append((pos,gpu[k]));idx=-2
                    elif k in ram:
                        idx=ram[k];self.stats['ram_hits']+=1
                        self.used.add(k)
                    origin.append(idx)
                self.stats['gpu_hits']+=len(hits)
                self.stats['requests']+=len(part)
                yield part,origin,[-1]*len(part),hits,put
