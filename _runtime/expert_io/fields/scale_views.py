"""Share immutable scale-only file sections across devices and intervals in this process."""
from pathlib import Path
import time,ctypes as ct
import numpy as np
bank={}
def mount(src,layers,check=lambda:None):
    from packed import keys,sizes
    import json
    assert not bank and tuple(sizes)==(1048576,16384,524288,2048)
    t=time.perf_counter()
    addr={}
    maps=[]
    total=0
    for i in layers:
        check()
        file=Path(src.files[i+1])
        with file.open('rb') as f:
            header=int.from_bytes(f.read(8),'little')
            assert 0<header<=64*1024**2
            meta=json.loads(f.read(header))
        cols=[]
        for f in (1,3):
            a,b=meta[f'block.layers.{i}.mlp.moe_mlp.'+keys[f]]['data_offsets']
            off=header+8+a
            assert off==src.offsets[i][f] and b-a==4096*sizes[f] and off+b-a<=file.stat().st_size
            v=np.memmap(file,mode='r',offset=off,shape=(4096,sizes[f]),dtype=np.uint8)
            assert v.flags.c_contiguous and not v.flags.writeable
            maps.append(v)
            cols.append(v.ctypes.data)
            total+=v.nbytes
        addr[i]=(ct.c_void_p*2)(*cols)
    bank.update(views=maps,source=src,table=addr)
    return dict(count=len(maps),mapped_B=total,setup_s=time.perf_counter()-t)
def warm(check,bench):
    import psutil
    from view_ranges import ranges
    resident={i:np.zeros(4096,dtype=np.bool_) for i in bank['table']}
    for d,layout in enumerate(bench.layouts):
        for kind,i,ids in ranges(layout,d,bench.params['map_add']):
            resident[i][ids]=True
    t=time.perf_counter()
    x=0;count=0
    for j,i in enumerate(bank['table']):
        check()
        if psutil.virtual_memory().available<12*2**30:break
        # Skip every range already on the CPU or the regular mapped path.
        edges=np.flatnonzero(np.diff(np.r_[False,~resident[i],False]))
        for v in bank['views'][2*j:2*j+2]:
            for a,b in edges.reshape(-1,2):
                span=v[a:b].reshape(-1)
                x+=int(span[::4096].sum())+int(span[-1])
                count+=span.nbytes
    return dict(warm_s=time.perf_counter()-t,fingerprint=x,warm_span_B=count)
def select_views(src):
    assert src is bank['source']
    return bank['table']
def unmount():
    # Call only after both lanes and all workers have drained.
    bank.clear()
