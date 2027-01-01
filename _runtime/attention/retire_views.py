"""One-step requests only. Drop completed expert views after both workers have drained."""
import mmap,weakref,psutil,time
import numpy as np
from mapped_pages import Shelf,SIZES

class Ephemeral(Shelf):
    def view(self,layer,key0,count):
        first=key0-layer*4096
        assert 0<=first and first+count<=4096
        src=self.source
        with open(src.files[layer+1],'rb') as f:
            mm=mmap.mmap(f.fileno(),length=0,access=mmap.ACCESS_READ)
        # Dense and graph inputs continue to use their own original backing.
        parts=[np.frombuffer(mm,dtype=np.uint8,count=count*u,offset=off+first*u).reshape(count,u)
               for u,off in zip(SIZES,src.offsets[layer])]
        assert all(not x.flags.writeable for x in parts)
        return parts

class Retire:
    def __init__(self,owner,trace,tracker):
        assert all(not s.catalog for s in owner.shelves)
        owner.shelves=[Ephemeral(s.source) for s in owner.shelves]
        self.rows=trace.other['release_views']=[]
        self.trace=trace
        self.pages=tracker
        self.proc=psutil.Process()
    def __call__(self,i,eng):
        tic=time.perf_counter()
        n=0
        pending=[]
        before=self.proc.memory_info().rss
        if 2<=i<=37:
            assert self.trace.joins[-1]['layer']==i and self.trace.joins[-1]['drained']<=self.trace.us(tic)
            assert i not in self.trace.priority.pending
            for lane in eng.lanes:
                assert isinstance(lane.shelf,Ephemeral)
                assert not lane.running or lane.running[0]!=i
                pack=lane.readers.inner
                # Invalidate lookup first. Only drop Python ownership. Never
                # forcibly unmap a buffer or touch another layer's pointers.
                key,count,ptr=pack.pieces.pop(i)
                start,buf=lane.shelf.catalog.pop(i)
                assert key==start and count==len(buf[0])
                assert all(ptr[j]==part.ctypes.data for j,part in enumerate(buf))
                pending.extend(weakref.ref(part) for part in buf)
                n+=sum(part.nbytes for part in buf)
                del ptr,buf
        self.rows.append(dict(i=i,bytes=n,views_live=sum(p() is not None for p in pending),
            before=before,after=self.proc.memory_info().rss,counters=self.pages.peek(),s=time.perf_counter()-tic))
