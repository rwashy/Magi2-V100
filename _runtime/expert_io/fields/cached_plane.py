"""One overlapped file handle + bounded event ring per active reader."""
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
lib=c.CDLL(str(Path(__file__).with_name('cached_plane.dll')))
lib.setup.argtypes=[I,I];lib.setup.restype=P
lib.destroy.argtypes=[P];lib.destroy.restype=None
lib.fetch.argtypes=[P,P,P,I,P,I,P,P,P,P,I,I,P,P];lib.fetch.restype=U
SIZE=56*2**20
class Readers:
    def __init__(self,source,depth=5,mib=8):
        self.source=source
        self.local=threading.local()
        self.states=[]
        self.shape=depth,mib
        from scale_views import select_views
        self.views=select_views(source)
        self.offsets={i:(L*4)(*a) for i,a in source.offsets.items()}
    def read(self,layer,ptr,host,cap,ids,origin,admit,event,gpu):
        t=perf_counter()
        if event is not None:event.synchronize()
        w=perf_counter()
        if not hasattr(self.local,'state'):
            ctx=lib.setup(*self.shape)
            if not ctx:raise MemoryError('I/O queue or events')
            self.local.state=[ctx,None,-1,Counter()]
            self.states.append(self.local.state)
        state=self.local.state
        if state[2]!=layer:
            if state[1]:K.CloseHandle(state[1])
            state[1]=None;state[2]=-1
            fd=K.CreateFileW(str(self.source.files[layer+1]),0x80000000,3,None,3,0x60000000,None)
            if fd==P(-1).value:raise c.WinError(c.get_last_error())
            state[1]=fd;state[2]=layer
        n=len(ids)
        if n!=len(origin) or n!=len(admit) or not 1<=n<=32:raise ValueError('page batch')
        A=I*n
        out=(L*8)()
        err=lib.fetch(state[0],state[1],ptr,SIZE,host,cap,self.offsets[layer],A(*ids),A(*origin),A(*admit),n,gpu,out,self.views[layer])
        if err:raise c.WinError(err)
        s=state[3]
        s['slot_s']+=w-t
        for key,ticks in zip(('win_wait_s','bytes_staged','submit_s','cache_s'),out[3:7]):
            s[key]+=ticks if key=='bytes_staged' else ticks/freq.value
        s['read_bytes']+=out[1];s['calls']+=out[0]
        s['read_pages']+=out[2];s['jobs']+=1
        s['max_depth']=max(s['max_depth'],out[7])
        return *out[:3],perf_counter()-t,out[4]
    def stats(self):
        r=Counter()
        for _,_,_,stats in self.states:r.update(stats)
        r['max_depth']=max([s[3]['max_depth'] for s in self.states]+[0])
        return dict(r)
    def close(self):
        for state in self.states:
            if state[1]:K.CloseHandle(state[1]);state[1]=None
            if state[0]:lib.destroy(state[0]);state[0]=None
        self.states.clear()
