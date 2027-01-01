"""Keep a single outstanding layer. Invalidate pointers at the layer fence.
Start dropping the detached references once the next dense attention is on both GPUs.
"""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as now
import weakref
from retire_views import Retire,Ephemeral

class Deferred(Retire):
    def __init__(self,*args):
        super().__init__(*args)
        self.pool=ThreadPoolExecutor(1,thread_name_prefix='readonly_drop')
        self.future=None
        self.pending=None
        self.pending_row=None
    def wrap(self,flash):
        old=flash.fn.group
        def after_primary():
            if self.pending is not None:
                i=self.pending_row['i']
                assert len(flash.units)%40==i+1 and self.future is None
                parts,self.pending=self.pending,None
                self.pending_row['dispatch_us']=self.trace.us(now())
                self.future=self.pool.submit(self.drop,parts,self.pending_row)
        def group(q,*args):
            result=old(q,*args)
            if q.device.index==0:after_primary()
            return result
        flash.fn.after_primary=after_primary
        flash.fn.group=group
    def drop(self,parts,row):
        tic=now()
        row['start_us']=self.trace.us(tic)
        refs=[weakref.ref(p) for p in parts]
        parts.clear()
        row.update(views_live=sum(r() is not None for r in refs),after=self.proc.memory_info().rss)
        row.update(end_us=self.trace.us(now()),s=now()-tic)
        assert row['views_live']==0
    def __call__(self,i,eng):
        tic=now()
        assert self.pending is None
        if self.future is not None:
            assert self.pending_row['i']==i-1
            self.future.result()
            self.pending_row['wait_s']=now()-tic
            self.future=self.pending_row=None
        row=dict(step=eng.lanes[0].rounds,i=i,bytes=0,views_live=0,before=self.proc.memory_info().rss,after=self.proc.memory_info().rss,
                 counters=self.pages.peek(),s=0.,wait_s=0.)
        if 2<=i<=37:
            assert self.trace.joins[-1]['layer']==i and self.trace.joins[-1]['drained']<=self.trace.us(tic)
            assert i not in self.trace.priority.pending
            parts=[]
            for lane in eng.lanes:
                assert isinstance(lane.shelf,Ephemeral)
                assert not lane.running or lane.running[0]!=i
                key,count,ptr=lane.readers.inner.pieces.pop(i)
                start,buf=lane.shelf.catalog.pop(i)
                assert key==start and count==len(buf[0])
                assert all(ptr[j]==p.ctypes.data for j,p in enumerate(buf))
                row['bytes']+=sum(p.nbytes for p in buf)
                parts.extend(buf)
                del ptr,buf
            self.pending_row=row
            self.pending=parts
        row.update(detach_s=now()-tic)
        self.rows.append(row)
    def close(self):
        self.pool.shutdown(wait=True)
        if self.future is not None:self.future.result()
