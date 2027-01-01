"""Reuse per-worker Windows ring contexts. No new speculation or cache entries."""
from time import perf_counter
from lookthrough import Carry,copy_runs
from overlap import Readers

class Borrowed:
    # Producer and demand channels execute on the same bounded broker. The
    # actual handle/state belongs to the calling thread in the shared Readers.
    # The owner, not this view, accounts all Windows counters and closes states.
    def __init__(self,owner):self.owner=owner
    def read(self,*args):return self.owner.read(*args)
    def stats(self):return {'max_depth':0}
    def close(self):self.owner=None

class Direct:
    def __init__(self,owner):self.owner=owner
    def read(self,layer,ptr,host,cap,ids,origin,admit,event):
        if -1 in origin:
            return self.owner.read(layer,ptr,host,cap,ids,origin,admit,event)
        # A mapped-only packet is filled by MappedIO after this call. Creating
        # a 5 x 16 MiB Windows disk queue in a CPU copy worker is unnecessary.
        start=perf_counter()
        if event is not None:event.synchronize()
        assert len(ids)==len(origin)==len(admit) and 0<len(ids)<=256
        assert all(0<=k<cap or k==-2 for k in origin) and all(a==-1 for a in admit)
        copy_runs([(j,k) for j,k in enumerate(origin) if k>=0],ptr,host)
        return 0,0,0,perf_counter()-start
    def stats(self):return self.owner.stats()
    def close(self):self.owner.close()

def bundles(tiles):
    """Distribute resident packets among adjacent cold pairs. Never hold a
    ready result for another batch or make one lane wait on the other."""
    hot=[t for t in tiles if not t.cold]
    cold=[t for t in tiles if t.cold]
    if not hot or not cold:return tiles
    packs=[]
    j=0
    while j<len(cold):
        n=1+int(j+1<len(cold) and cold[j].adjacent(cold[j+1]))
        packs.append(cold[j:j+n])
        j+=n
    out=[]
    h=0
    for i,pack in enumerate(packs):
        target=(i+1)*len(hot)//len(packs)
        out.extend(hot[h:target])
        out.extend(pack)
        h=target
    assert h==len(hot) and len(out)==len(tiles)
    return out

class Compact(Carry):
    def monitor(self,log):
        super().monitor(log)
        mapped=self.readers.inner.inner
        owner=mapped.direct
        assert isinstance(owner,Readers) and not owner.states
        assert isinstance(self.early.inner,Readers) and not self.early.inner.states
        self.early.inner.close()
        self.early.inner=Borrowed(owner)
        mapped.direct=Direct(owner)
        self.stats['shared_read_scratch']=1
        log.other['shared_scratch']=True
        log.other['early_qd'],log.other['early_mib']=owner.shape
    def order_tiles(self,tiles):
        for t in tiles:t.prefetched=any(k in self.prefetched for k in t.keys)
        return bundles(tiles)
    def finish(self):
        # Read the high-water marks while the owning reader is still live.
        owner=self.early.inner.owner
        self.stats['ring_states']=len(owner.states)
        self.stats['ring_reserve_B']=len(owner.states)*owner.shape[0]*(owner.shape[1]*2**20+4096)
        super().finish()
