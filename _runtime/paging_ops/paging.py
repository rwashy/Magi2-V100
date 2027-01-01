"""Read-only Windows memory telemetry. System counters include ALL processes."""
import ctypes as c
from ctypes import wintypes as w
import mmap,time,sys
D=w.DWORD
P=c.c_void_p
nt=c.WinDLL('ntdll')
nt.NtQuerySystemInformation.argtypes=[D,P,D,c.POINTER(D)]
nt.NtQuerySystemInformation.restype=c.c_long

class Usage(c.Structure):
    _fields_=[(k,D) for k in ('next','capacity','used','peak')]

def pagefiles():
    blob=c.create_string_buffer(65536)
    size=D()
    rc=nt.NtQuerySystemInformation(18,blob,len(blob),c.byref(size))
    if rc or not size.value:return {}
    off=0
    info={k:0 for k in ('capacity','used','peak')}
    while off+c.sizeof(Usage)<=size.value:
        row=Usage.from_buffer(blob,off)
        if row.used>row.capacity or row.peak>row.capacity:return {}
        for k in info:info[k]+=getattr(row,k)*mmap.PAGESIZE
        if row.next==0:return info
        if row.next<16:return {}
        off+=row.next
    return {}

class Raw(c.Structure):
    _fields_=[('code',D),('ft',w.FILETIME),('first',c.c_int64),('second',c.c_int64),('multi',D)]

pdh=c.WinDLL('pdh')
for name,args in {
    'PdhOpenQueryW':[w.LPCWSTR,c.c_size_t,c.POINTER(P)],
    'PdhAddEnglishCounterW':[P,w.LPCWSTR,c.c_size_t,c.POINTER(P)],
    'PdhCollectQueryData':[P],
    'PdhGetRawCounterValue':[P,c.POINTER(D),c.POINTER(Raw)],
    'PdhCloseQuery':[P],
}.items():
    f=getattr(pdh,name)
    f.argtypes=args
    f.restype=D

class Tracker:
    def __init__(self):
        self.q=P()
        self.counters={}
        if pdh.PdhOpenQueryW(None,0,c.byref(self.q)):return
        paths={'output':r'\Memory\Pages Output/sec','input':r'\Memory\Pages Input/sec',
               'writes':r'\Memory\Page Writes/sec','reads':r'\Memory\Page Reads/sec'}
        for key,path in paths.items():
            handle=P()
            if not pdh.PdhAddEnglishCounterW(self.q,path,0,c.byref(handle)):
                self.counters[key]=handle
    def peek(self):
        rec=pagefiles()
        if self.q and not pdh.PdhCollectQueryData(self.q):
            for name,handle in self.counters.items():
                raw=Raw()
                if not pdh.PdhGetRawCounterValue(handle,None,c.byref(raw)) and raw.code in (0,1):
                    rec[name]=raw.first
        return rec
    def close(self):
        if self.q:
            pdh.PdhCloseQuery(self.q)
            self.q=P()
    def delta(self,a):
        b=self.peek()
        keys=sorted(a.keys()&b.keys())
        return dict(before=a,after=b,change={k:b[k]-a[k] for k in keys},page_size=mmap.PAGESIZE)
