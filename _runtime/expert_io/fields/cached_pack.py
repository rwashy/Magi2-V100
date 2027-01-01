"""Read-only Windows ring with optional streaming stores and persistent handles per worker."""
import ctypes as c,threading,os
from collections import Counter
from pathlib import Path
from time import perf_counter
PAGE=1591296
K=c.WinDLL('kernel32',use_last_error=True)
P,I,U,L=c.c_void_p,c.c_int,c.c_uint,c.c_int64
K.CreateFileW.argtypes=[c.c_wchar_p,U,U,P,U,U,P]
K.CreateFileW.restype=P
K.CloseHandle.argtypes=[P]
freq=L()
if not K.QueryPerformanceFrequency(c.byref(freq)):raise c.WinError(c.get_last_error())
lib=c.CDLL(str(Path(__file__).with_name('cached_pack.dll')))
lib.setup.argtypes=[I,I,I];lib.setup.restype=P
lib.destroy.argtypes=[P];lib.destroy.restype=None
lib.pull.argtypes=[P,P,P,P,I,P,P,P,P,I,P,P];lib.pull.restype=U
lib.hotpack.argtypes=[P,P,I,P,I,P,I,P,I,I];lib.hotpack.restype=U
class Readers:
    def __init__(self,source,depth=5,mib=8,nt=True):
        self.nt=int(nt)
        self.source=source
        self.local=threading.local()
        self.states=[]
        self.shape=depth,mib
        from scale_views import select_views
        self.views=select_views(source)
        self.offsets={i:(L*4)(*a) for i,a in source.offsets.items()}
    def read(self,layer,ptr,host,cap,ids,origin,admit,event):
        t=perf_counter()
        if event is not None:event.synchronize()
        w=perf_counter()
        if not hasattr(self.local,'state'):
            ctx=lib.setup(*self.shape,self.nt)
            if not ctx:raise MemoryError('I/O queue or events')
            self.local.state=[ctx,None,{},Counter()]
            self.states.append(self.local.state)
        state=self.local.state
        if layer not in state[2]:
            fd=K.CreateFileW(str(self.source.files[layer+1]),0x80000000,3,None,3,0x60000000,None)
            if fd==P(-1).value:raise c.WinError(c.get_last_error())
            state[2][layer]=fd
            state[3]['opens']+=1
        state[1]=state[2][layer]
        n=len(ids)
        if n!=len(origin) or n!=len(admit) or not 1<=n<=256:raise ValueError('page batch')
        A=I*n
        out=(L*8)()
        err=lib.pull(state[0],state[1],ptr,host,cap,self.offsets[layer],A(*ids),A(*origin),A(*admit),n,out,self.views[layer])
        if err:raise c.WinError(err)
        s=state[3]
        s['slot_s']+=w-t
        for key,ticks in zip(('win_wait_s','pack_s','submit_s','cache_s'),out[3:7]):
            s[key]+=ticks/freq.value
        s['read_bytes']+=out[1];s['calls']+=out[0]
        s['read_pages']+=out[2];s['jobs']+=1
        s['max_depth']=max(s['max_depth'],out[7])
        return *out[:3],perf_counter()-t
    def stats(self):
        r=Counter()
        for _,_,_,stats in self.states:r.update(stats)
        r['max_depth']=max([s[3]['max_depth'] for s in self.states]+[0])
        return dict(r)
    def close(self):
        for state in self.states:
            for fd in state[2].values():K.CloseHandle(fd)
            state[2].clear();state[1]=None
            if state[0]:lib.destroy(state[0]);state[0]=None
        self.states.clear()

class Assemble:
    """Mixed RAM / queued / mapped rows. Write to a single event-owned DMA slot."""
    def __init__(self,lane,engine,nt=True):
        self.lane=lane
        self.engine=engine
        self.pieces={i:(key,len(b[0]),(P*4)(*(a.ctypes.data for a in b))) for i,(key,b) in lane.shelf.catalog.items()}
        for key,b in lane.shelf.catalog.values():
            assert [x.shape[1] for x in b]==[1048576,16384,524288,2048]
            assert all(x.dtype.itemsize==1 and x.flags.c_contiguous and not x.flags.writeable for x in b)
        self.nt=int(nt)
        self.tx=threading.local()
        self.accum=[]
        self.vector=None
        if lane.recipe.get("vector"):
            from cached_plane import Readers as VectorReader
            self.vector=VectorReader(engine.source,depth=engine.shape[0],mib=engine.shape[1])
    def read(self,layer,ptr,host,cap,ids,origin,admit,event):
        tick=perf_counter()
        if event is not None:event.synchronize()
        t=perf_counter()
        l=self.lane
        assert cap==l.direct_capacity and cap==len(l.host.data) and host==l.host.data.data_ptr()
        assert len(ids)==len(origin)==len(admit) and 1<=len(ids)<=64
        key,n,tab=self.pieces[layer]
        cold=0;hot=0
        origin=origin.copy()
        max_rows=len(l.staged) if l.staged is not None else len(l.carry_ids)
        filtered=[]
        for j,k in enumerate(origin):
            if k>=cap+4096:
                assert 0<=k-cap-4096<len(l.carry_ids) and ids[j]==l.carry_ids[k-cap-4096]
            elif k>=cap:assert 0<=k-cap<n and key+k-cap==layer*4096+ids[j]
            if cap-224<=k<cap and l.staged is not None:
                assert layer*4096+ids[j] in l.prefetched
                origin[j]=cap+4096+l.recipe['extra']+k-cap+224
            if k==-1:cold+=1
            if k>=0:hot+=1
            filtered.append(-2 if k>=0 else k)
            assert admit[j]<0 or k==-1
        if self.vector and ptr in l.length_by_addr:
            assert len(ids)==cold<=32 and all(v==-1 for v in admit) and ptr%4096==0
            assert l.length_by_addr[ptr]==0
            calls,size,miss,_,length=self.vector.read(layer,ptr,host,cap,ids,origin,admit,None,0)
            assert miss==cold and length==size+4096+miss*18432 and not hot
            l.length_by_addr[ptr]=length
        elif cold:
            calls,size,miss,_=self.engine.read(layer,ptr,host,cap,ids,filtered,admit,None)
            assert miss==cold
        else:calls=size=0
        t1=perf_counter()
        if hot:
            ret=lib.hotpack(ptr,host,cap,l.carry_ptr,max_rows,tab,n,(I*len(ids))(*origin),len(ids),self.nt)
            if ret:raise c.WinError(ret)
        end=perf_counter()
        if not hasattr(self.tx,'s'):
            self.tx.s=Counter()
            self.accum.append(self.tx.s)
        m=self.tx.s
        m['regular_jobs']+=1
        m['dma_reuse_s']+=t-tick
        m['hot_s']+=end-t1
        m['hot_pages']+=hot
        return calls,size,cold,end-tick
    def stats(self):
        z=Counter(self.engine.stats())
        if self.vector:
            v=self.vector.stats()
            z['vector_io_bytes']=v.get('read_bytes',0)
            z['vector_calls']=v.get('calls',0)
            z['vector_pages']=v.get('read_pages',0)
            z['max_depth']=max(z['max_depth'],v.pop('max_depth'))
            z.update(v)
        for v in self.accum:z.update(v)
        return dict(z)
    def close(self):
        self.engine.close()
        if self.vector:self.vector.close()
        self.lane=None
        self.pieces.clear()
