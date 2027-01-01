"""Reuse contiguous prefetch runs directly on the H2D stream. No changes to IDs or arithmetic."""
from time import perf_counter
from threading import Lock
import torch
from interleave import Pipeline
from overlap import PAGE

def spans(l,tile):
    if tile.hits or tile.put or tile.cold or not tile.prefetched:return None
    cap=len(l.host.data)
    rows=[]
    for j,k in enumerate(tile.origin):
        if cap-224<=k<cap:
            assert tile.keys[j] in l.prefetched
            idx=l.recipe['extra']+k-(cap-224)
        elif k>=cap+4096:
            idx=k-cap-4096
            assert idx<len(l.carry_ids) and tile.keys[j]%4096==l.carry_ids[idx]
        else:return None
        rows.append((j,idx))
    parts=list(l.runs(rows))
    # Avoid a chain of individual DMA commands for fragmented rows.
    if len(parts)>5:return None
    assert parts and sum(n for _,_,n in parts)==len(tile.keys)
    assert all(0<=k and k+n<=len(l.staged) for _,k,n in parts)
    return parts

class Redirect:
    """The observed upload event fences the entire shared prefetch allocation.
    Readers consume only a single active generation at any instant."""
    def __init__(self,owner,l):
        self.owner=owner
        self.l=l
        self.lock=Lock()
        self.last=None
    def stats(self):return {'max_depth':0}
    def close(self):self.owner=self.l=None
    def read(self,i,ptr,host,cap,ids,origin,save,event):
        l=self.l
        assert host is None and cap==0 and event is None
        start=l.host.data.data_ptr()+(len(l.host.data)-224)*PAGE
        if start<=ptr<start+224*PAGE:
            delta=ptr-start
            assert delta%PAGE==0 and delta+len(ids)*PAGE<=224*PAGE
            ptr=l.carry_ptr+l.recipe['extra']*PAGE+delta
        assert l.carry_ptr<=ptr and ptr+len(ids)*PAGE<=l.carry_ptr+l.staged.nbytes
        guard=l.stage_gate
        if guard is not None and guard is not self.last:
            with self.lock:
                if guard is not self.last:
                    t=perf_counter()
                    guard.synchronize()
                    l.stats['staging_sync_s']+=perf_counter()-t
                    l.stats['staging_fences']+=1
                    self.last=guard
        return self.owner.read(i,ptr,host,cap,ids,origin,save,None)

class DMA(Pipeline):
    def run(self,ops,window,features):
        l=self.lane
        self.threshold=None
        if l.d==0 and l.recipe.get('tail'):
            self.threshold=l.log.branch.schedule(l.recipe['seconds'],l.layer,window.total)
        super().run(ops,window,features)
        assert self.threshold is None
    def pump(self,ops,window,force):
        if self.threshold is not None:
            submitted=window.total-window.left-len(self.ready)-len(self.transfer)
            if submitted>=self.threshold:
                self.lane.log.branch.launch(self.lane.probe)
                self.threshold=None
        super().pump(ops,window,force)
    def upload(self,tile,window):
        if tile.vector:
            l=self.lane
            size=l.length_by_addr.pop(l.hostplanes[tile.slot].data_ptr())
            assert 4096<size<=l.hostplanes.shape[1] and not tile.dma and not tile.hits and not tile.put
            ds=self.seq%l.transfer_depth
            self.seq+=1
            with torch.cuda.stream(l.stream):
                if l.done[ds] is not None:l.stream.wait_event(l.done[ds])
                l.probe.point('a',l.stream)
                l.deviceplanes[ds,:size].copy_(l.hostplanes[tile.slot,:size],non_blocking=True)
                l.sent[tile.slot]=l.stream.record_event()
                l.probe.point('b',l.stream)
                copied=l.stream.record_event()
            l.stats['h2d_bytes']+=size
            l.stats['plane_batches']+=1
            l.stats['plane_bytes']+=size
            l.stats['plane_payload']+=len(tile.keys)*PAGE
            self.transfer.append((tile,ds,l.devbuf[ds,:len(tile.keys)],copied))
            window.recycle(tile)
            return
        if not tile.dma:
            return super().upload(tile,window)
        l=self.lane
        ds=self.seq%l.transfer_depth
        self.seq+=1
        dst=l.devbuf[ds,:len(tile.keys)]
        with torch.cuda.stream(l.stream):
            if l.done[ds] is not None:l.stream.wait_event(l.done[ds])
            l.probe.point('a',l.stream)
            for j,k,n in tile.dma:
                dst[j:j+n].copy_(l.staged[k:k+n],non_blocking=True)
            l.probe.point('b',l.stream)
            copied=l.stream.record_event()
            # No write to l.slots[tile.slot] occurred. Keep its old event.
            l.stage_gate=copied
        l.stats['h2d_bytes']+=PAGE*len(tile.keys)
        l.stats['staged_direct_bytes']+=PAGE*len(tile.keys)
        l.stats['staged_direct_runs']+=len(tile.dma)
        l.stats['staged_direct_batches']+=1
        self.transfer.append((tile,ds,dst,copied))
        window.recycle(tile)
    def unpack_one(self,ops):
        l=self.lane
        if not l.recipe.get("unpack"):
            return super().unpack_one(ops)
        assert self.prepare
        tile,ds,raw,copied=self.transfer.popleft()
        k=self.ix%self.count
        self.ix+=1
        with torch.cuda.stream(self.expand):
            self.expand.wait_event(copied)
            if self.used[k] is not None:self.expand.wait_event(self.used[k])
            l.probe.point('u',self.expand)
            l.fields.unpack(l.deviceplanes[ds] if tile.vector else raw,len(tile.keys),
                            self.gates[k],self.downs[k],tile.vector)
            l.probe.point('v',self.expand)
            ready=self.expand.record_event()
        self.ready.append((tile,ds,raw,k,ready))
