"""Voluntary read-only mapping population. No VirtualLock, write, eviction or file copies."""
from time import perf_counter as clock
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import mmap
import psutil
import numpy as np
from scheduler import GiB,remaining
from overlap import PAGE
from mapped_pages import Entry,prefetch,K
import ctypes as c
from quotas import layers
def touch(pieces):
    size=0
    # Issue a fresh hint immediately before following the mapped addresses,
    # then read a single byte on each 4 KiB OS page, including the last one.
    work=(Entry*4)(*(Entry(a.ctypes.data,a.nbytes) for a in pieces))
    success=bool(prefetch(K.GetCurrentProcess(),4,work,0))
    for a in pieces:
        assert a.flags.c_contiguous and not a.flags.writeable and a.dtype==np.uint8
        flat=a.reshape(-1)
        np.bitwise_xor.reduce(flat[::mmap.PAGESIZE])
        int(flat[-1])
        size+=a.nbytes
    return size,success

def fill(owner,after,rolling=None):
    assert mmap.PAGESIZE==4096
    if not after:owner.population=set()
    limit=(32 if after else 16)*GiB
    headroom=(20.5 if after else 27)*GiB
    reserve=15*GiB
    if rolling is not None:
        # Budget from idle headroom, independent of when the thread gets CPU time.
        # Keep live limits while the inference workers allocate their own queues.
        assert after
        cap,progress=rolling
        limit=min(limit,cap)
        headroom=12.2*GiB
        reserve=11*GiB
    assert owner.device_count==2
    proc=psutil.Process()
    before=proc.io_counters()
    ws=proc.memory_info().rss
    start=clock();size=0
    low=psutil.virtual_memory().available
    done=[]
    reason='complete'
    with ThreadPoolExecutor(2) as pool:
        for i in layers:
            if i in owner.population:continue
            if rolling is not None and i<=progress()+1:
                reason='demand';break
            owner.check()
            t=clock()
            bits=[s.catalog[i][1] for s in owner.shelves]
            n=sum(len(p[0]) for p in bits)
            free=psutil.virtual_memory().available
            low=min(low,free)
            if remaining()<reserve or free<headroom+n*PAGE:
                reason='reserve';break
            if size+n*PAGE>limit:reason='cap';break
            info=list(pool.map(touch,bits))
            assert sum(v[0] for v in info)==n*PAGE
            size+=n*PAGE
            done.append(dict(layer=i,pages=n,hints=sum(v[1] for v in info),elapsed=clock()-t))
            owner.population.add(i)
    final=proc.io_counters()
    assert final.write_bytes==before.write_bytes and final.write_count==before.write_count
    result=dict(after=after,stop=reason,slots=size//PAGE,bytes=size,rows=done,seconds=clock()-start,
                write_bytes=0,process_read=final.read_bytes-before.read_bytes,
                min_free=min(low,psutil.virtual_memory().available),ws_delta=proc.memory_info().rss-ws)
    if rolling is not None:
        result.update(concurrent=True,cap=cap,progress_at_end=progress())
    return result
