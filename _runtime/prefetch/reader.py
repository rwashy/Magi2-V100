import ctypes as c,threading
from pathlib import Path
from pager import K,PAGE
assert PAGE==1591296
fn=c.CDLL(str(Path(__file__).resolve().with_name('readpack.dll'))).readpack
fn.argtypes=[c.c_void_p]*4+[c.c_int]+[c.c_void_p]*4+[c.c_int,c.c_void_p]
fn.restype=c.c_uint
class Readers:
    def __init__(self,source):
        self.source=source
        self.local=threading.local()
        self.states=[]
    def read(self,layer,ptr,host,cap,ids,origin,admit,event):
        from time import perf_counter
        t=perf_counter()
        if event is not None:event.synchronize()
        if not hasattr(self.local,'state'):
            buf=c.create_string_buffer(32*1048576+8192)
            self.local.state=[buf,None,-1]
            self.states.append(self.local.state)
        state=self.local.state
        if state[2]!=layer:
            if state[1]:K.CloseHandle(state[1])
            state[1]=None;state[2]=-1
            h=K.CreateFileW(str(self.source.files[layer+1]),0x80000000,3,None,3,0x20000000,None)
            if h==c.c_void_p(-1).value:raise c.WinError(c.get_last_error())
            state[1]=h;state[2]=layer
        aligned=(c.addressof(state[0])+4095)&~4095
        n=len(ids)
        assert n==len(origin)==len(admit) and 0<n<=32
        I=c.c_int*n
        out=(c.c_int64*3)()
        err=fn(state[1],aligned,ptr,host,cap,(c.c_int64*4)(*self.source.offsets[layer]),
               I(*ids),I(*origin),I(*admit),n,out)
        if err:raise c.WinError(err)
        return *out,perf_counter()-t
    def close(self):
        for s in self.states:
            if s[1]:K.CloseHandle(s[1]);s[1]=None
        self.states.clear()
