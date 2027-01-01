"""Reuse unneeded pinned queue slots for bounded next-layer reads.

Only previously routed, non-resident keys qualify for additional prefetch.
On the first step there is no history. Each lookup for computation still
comes from the current layer's complete original router. No activation spill.
"""
from time import perf_counter as clock
import ctypes
from overlap import PAGE
from measure_lane import EarlyFuture

BASE=4096

def copy_runs(items,dst,source):
    """Copy only requested rows. Coalesce adjacent source + destination pages."""
    j=0
    while j<len(items):
        pos,idx=items[j]
        stop=j+1
        while stop<len(items) and items[stop]==(pos+stop-j,idx+stop-j):
            stop+=1
        ctypes.memmove(dst+pos*PAGE,source+idx*PAGE,(stop-j)*PAGE)
        j=stop

class BufferedReader:
    def __init__(self,base,lane):
        self.inner=base
        self.lane=lane
    def stats(self):return self.inner.stats()
    def close(self):
        self.inner.close()
        self.lane=None
    def read(self,layer,ptr,host,cap,ids,origin,admit,event):
        lane=self.lane
        extra=[]
        regular=[]
        needs_reader=False
        start=clock()
        for j,k in enumerate(origin):
            if k>=cap+BASE:
                idx=k-cap-BASE
                assert idx<len(lane.carry_ids) and ids[j]==lane.carry_ids[idx]
                extra.append((j,idx))
            elif k==-1 or k>=cap:needs_reader=True
            elif k>=0:regular.append((j,k))
        if needs_reader:
            if not extra:return self.inner.read(layer,ptr,host,cap,ids,origin,admit,event)
            clean=origin.copy()
            for j,_ in extra:clean[j]=-2
            calls,total,miss,_=self.inner.read(layer,ptr,host,cap,ids,clean,admit,event)
        else:
            if event is not None:event.synchronize()
            assert not any(k>=0 for k in admit)
            calls=total=miss=0
            copy_runs(regular,ptr,host)
        copy_runs(extra,ptr,lane.carry_ptr)
        return calls,total,miss,clock()-start

def choose(previous,base,prefix,cpu,gpu,limit):
    # Keep addresses increasing. Never reload a GPU, RAM or mapped resident.
    return [k-base for k in previous if k>=base+prefix and k not in cpu and k not in gpu][:limit]

def spread(tiles):
    # Interleave warm and cold in the host window without a compute barrier.
    cold=[t for t in tiles if t.cold]
    hot=[t for t in tiles if not t.cold]
    n=len(tiles)
    if not cold or not hot:return tiles
    a=b=0
    out=[]
    for i in range(n):
        if (i+1)*len(cold)//n>a:
            out.append(cold[a]);a+=1
        else:
            out.append(hot[b]);b+=1
    assert a==len(cold) and b==len(hot)
    return out

class Carry:
    def monitor(self,log):
        super().monitor(log)
        self.history={}
        self.carry_ids=[]
        self.carry_next=[]
        self.carry_ptr=0
        self.carry_slots=[]
        self.carry_pages=0
        self.standard_depth=self.depth
        # Each allocation is an unbind of its own contiguous pinned slab.
        if self.depth>=22:
            self.carry_slots=self.slots[12:]
            self.carry_ptr=self.carry_slots[0].data_ptr()
            for i,s in enumerate(self.carry_slots):
                assert s.is_pinned() and s.data_ptr()==self.carry_ptr+32*i*PAGE
            self.carry_pages=len(self.carry_slots)*32
            self.slots=self.slots[:12]
            self.depth=len(self.slots)
        self.stats['queue_depth']=self.depth
        self.stats['carry_capacity']=self.carry_pages
        self.readers.inner=BufferedReader(self.readers.inner,self)
    def kick(self,i):
        if self.running:return
        super().kick(i)
        if not self.running:return
        layer,key0,slab,futures=self.running
        assert layer==i and not self.carry_next
        # source list is immutable until all launch futures are consumed.
        previous=self.history.get(i,())
        ids=choose(previous,key0,self.wide,self.host.index,self.dev.index,self.carry_pages)
        if not ids:return
        assert len(ids)<=self.carry_pages and sorted(set(ids))==ids
        assert all(0<=k<2048 for k in ids)
        start_id=key0%4096
        ids=[x+start_id for x in ids]
        self.carry_next=ids
        def fetch(pos):
            batch=ids[pos:pos+64]
            empty=[-1]*len(batch)
            return self.early.read(i,self.carry_ptr+pos*PAGE,None,0,batch,empty,empty,None)
        for start in range(0,len(ids),64):
            futures.append(EarlyFuture(self.producer.submit(fetch,start),self.probe))
    def plan(self,rows,H,E):
        self.carry_ids=self.carry_next
        self.carry_next=[]
        pool={self.layer*4096+key:len(self.host.data)+BASE+j for j,key in enumerate(self.carry_ids)}
        assert not (pool.keys() & self.host.index.keys()) and not (pool.keys() & self.dev.index.keys())
        self.host.index.update(pool)
        previous=[]
        hits=0
        for job in super().plan(rows,H,E):
            previous.extend(job[0])
            count=sum(k in pool for k in job[0])
            self.stats['predicted_used']+=count
            self.stats['ram_hits']-=count
            hits+=count
            yield job
        self.prefetched.update(pool)
        assert previous==sorted(set(previous)) and hits<=len(pool)
        self.history[self.layer]=previous
        self.stats['carry_requested']+=len(pool)
        self.stats['carry_used']+=hits
        self.probe.info.update(carry=len(pool),carry_hits=hits)
    def order_tiles(self,tiles):
        # Called once after the full exact plan is known. Mark temporary rows
        # here as Early.plan creates the ordinary prefetched map lazily.
        for t in tiles:
            t.prefetched=any(k in self.prefetched for k in t.keys)
        return spread(tiles)
