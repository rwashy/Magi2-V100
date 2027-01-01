"""Bounded unbuffered reads and direct decoding into the original guarded prefetch slots."""
import sys,ctypes as c,threading,time,json,hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
import zstandard as zstd
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import os
base=Path(os.environ['MAGI_AV_MODEL'])
trial=(5,21,36)
PAGE=1591296
bank=base/'pages.zst'
index=base/'pages.json'
def available():return bank.is_file() and index.is_file()
clock=time.perf_counter
K=c.WinDLL('kernel32',use_last_error=True)
Ptr,U=c.c_void_p,c.c_uint32
K.CreateFileW.argtypes=[c.c_wchar_p,U,U,Ptr,U,U,Ptr];K.CreateFileW.restype=Ptr
K.SetFilePointerEx.argtypes=[Ptr,c.c_int64,Ptr,U]
K.ReadFile.argtypes=[Ptr,Ptr,U,c.POINTER(U),Ptr]
K.CloseHandle.argtypes=[Ptr]
LIMIT=16*2**20
class Source:
    def __init__(self):
        meta=json.loads(index.read_text('utf8'))
        self.items={int(k):row for k,row in meta['pages'].items()}
        assert meta['page']==PAGE and meta['bytes']==bank.stat().st_size
        for i in trial:
            fname,size,mtime=meta['source'][str(i)]
            p=base/fname
            assert p.stat().st_size==size and p.stat().st_mtime_ns==mtime
        off=0
        for key,(a,n,z,h) in self.items.items():
            assert off==a and 0<n<=z<=PAGE+65536 and z%4096==0 and len(h)==64
            off+=z
        assert off==meta['bytes']
        self.storage=threading.local();self.fds=[]
        self.pool=ThreadPoolExecutor(8,thread_name_prefix='zstd_page')
        self.jobs=[]
    def worker(self):
        if not hasattr(self.storage,'slots'):
            fd=K.CreateFileW(str(bank),0x80000000,1,None,3,0x20000000,None)
            if fd==Ptr(-1).value:raise c.WinError(c.get_last_error())
            self.fds.append(fd)
            self.storage.slots=(fd,[c.create_string_buffer(LIMIT+4096) for _ in range(2)])
        return self.storage.slots
    def decode(self,pieces,addr,ptr):
        if not hasattr(self.storage,'z'):self.storage.z=zstd.ZstdDecompressor()
        for k,off,n in pieces:
            src=(c.c_ubyte*n).from_address(addr+off)
            dest=(c.c_ubyte*PAGE).from_address(ptr+k*PAGE)
            with self.storage.z.stream_reader(src,read_size=n) as rdr:
                if rdr.readinto(dest)!=PAGE or rdr.read(1)!=b'':raise IOError('invalid decoded page')
    def read(self,i,ids,ptr):
        tic=clock()
        assert 0<len(ids)<=64 and sorted(set(ids))==ids
        fd,slots=self.worker()
        groups=[]
        for k,idx in enumerate(ids):
            a,n,z,h=self.items[4096*i+idx]
            if not groups or a!=groups[-1][0]+groups[-1][1] or groups[-1][1]+z>LIMIT:
                groups.append([a,0,[]])
            group=groups[-1]
            group[2].append((k,group[1],n))
            group[1]+=z
        reads=0;disk_s=0;pending=[[],[]]
        def drain(fs):
            if fs:
                wait(fs)
                for f in fs:f.result()
                fs.clear()
        try:
            for j,(offset,size,pieces) in enumerate(groups):
                s=j%2
                drain(pending[s])
                addr=(c.addressof(slots[s])+4095)&~4095
                out=U()
                t=clock()
                if not K.SetFilePointerEx(fd,offset,None,0) or not K.ReadFile(fd,addr,size,c.byref(out),None):
                    raise c.WinError(c.get_last_error())
                assert out.value==size
                disk_s+=clock()-t
                reads+=size
                for pos in range(0,len(pieces),2):
                    pending[s].append(self.pool.submit(self.decode,pieces[pos:pos+2],addr,ptr))
        finally:
            tasks=pending[0]+pending[1]
            drain(tasks)
        return len(groups),reads,len(ids),clock()-tic,disk_s
    def bind(self,lane,trace):
        # Hook only the packed early reader *inside* the pre-existing DMA ownership fence.
        rdr=lane.early.inner.owner
        assert lane.readers.inner.engine is rdr
        fallback,stats=rdr.read,rdr.stats
        totals=Counter()
        def read(i,ptr,host,cap,ids,origin,admit,event):
            s=lane.rounds
            if (host is not None or i not in trial or trace.plan['study'][s-1] not in 'ZOQIJRHSXDABCTUPVLMNK' or
                    not all(i*4096+k in self.items for k in ids)):
                return fallback(i,ptr,host,cap,ids,origin,admit,event)
            assert cap==0 and event is None and all(x==-1 for x in origin+admit)
            calls,sz,n,wall,disk=self.read(i,ids,ptr)
            totals.update(read_bytes=sz,calls=calls,read_pages=n,jobs=1)
            self.jobs.append(dict(step=s,layer=i,d=lane.d,calls=calls,n=n,B=sz,wall_s=wall,disk_s=disk))
            return calls,sz,n,wall
        def summary():
            metrics=Counter(stats());metrics.update(totals);return dict(metrics)
        rdr.read=read;rdr.stats=summary
    def close(self):
        self.pool.shutdown()
        for fd in self.fds:assert K.CloseHandle(fd)
        self.fds.clear()
