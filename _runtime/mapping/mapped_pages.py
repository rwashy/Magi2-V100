"""Extend the immutable working set with a small subset of the existing ACCESS_READ maps.
OS residency is never assumed. Fallback on eviction is the original file mapping.
"""
import ctypes as C
from time import perf_counter as clock
import numpy as np
from scheduler import remaining,GiB
from pager import PAGE,SIZES
import psutil

K=C.WinDLL('kernel32',use_last_error=True)
class Entry(C.Structure):
    _fields_=[('addr',C.c_void_p),('n',C.c_size_t)]
prefetch=K.PrefetchVirtualMemory
prefetch.argtypes=[C.c_void_p,C.c_size_t,C.POINTER(Entry),C.c_ulong]
prefetch.restype=C.c_int
K.GetCurrentProcess.restype=C.c_void_p

class Shelf:
    def __init__(self,source):
        self.source=source
        self.catalog={}
    def view(self,layer,key0,count):
        first=key0-layer*4096
        assert 0<=first and first+count<=4096
        f=self.source.open(self.source.files[layer+1])
        mapping=f.readonly_mapping
        offsets=self.source.offsets[layer]
        pieces=[np.frombuffer(mapping,dtype=np.uint8,count=count*u,offset=off+first*u).reshape(count,u) for u,off in zip(SIZES,offsets)]
        assert all(not x.flags.writeable for x in pieces)
        return pieces

    def start(self,layer,key0,count,prime):
        t=clock()
        pieces=self.view(layer,key0,count)
        ok=False
        if prime:
            spans=(Entry*4)(*(Entry(a.ctypes.data,a.nbytes) for a in pieces))
            ok=bool(prefetch(K.GetCurrentProcess(),4,spans,0))
        self.catalog[layer]=(key0,pieces)
        return clock()-t,ok
    def pack(self,layer,slab,off):
        t=clock()
        key,pieces=self.catalog[layer]
        count=len(pieces[0])
        # Destination is separate ordinary RAM. The mapping is never writable.
        target=slab[off:off+count].numpy()
        assert target.shape==(count,PAGE)
        j=0
        for piece in pieces:
            u=piece.shape[1]
            np.copyto(target[:,j:j+u],piece)
            j+=u
        return clock()-t

def pressure_safe():
    return psutil.virtual_memory().available>16*GiB and remaining()>11*GiB
