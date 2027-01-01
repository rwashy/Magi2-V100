"""Ready-first, bounded pinned-host window over already routed weight groups.
At most one producer owns each slot until its transfer event is published.
"""
from collections import deque
from time import perf_counter as now
from threading import Event
from overlap import PAGE

class Reuse:
    def __init__(self,events):
        self.events=events
    def synchronize(self):
        for e in self.events:e.synchronize()

class Tile:
    __slots__=('ordinal','keys','origin','save','hits','put','head','spans','cold','prefetched','slot','dma','vector')
    def __init__(self,n,job,counts,offset,positions,lookahead):
        self.dma=None
        self.vector=False
        self.ordinal=n
        self.keys,self.origin,self.save,self.hits,self.put=job
        self.head=self.keys[0]%4096//256-offset
        assert 0<=self.head<8 and all(k%4096//256==self.head+offset for k in self.keys)
        self.cold=-1 in self.origin
        self.prefetched=any(k in lookahead for k in self.keys)
        self.spans=[]
        for j in range(0,len(self.keys),8):
            inds=self.keys[j:j+8]
            lens=[counts[self.head][k%256] for k in inds]
            start=positions[self.head]
            stop=start+sum(lens)
            assert min(lens)>0
            self.spans.append((j,len(inds),start,stop,lens))
            positions[self.head]=stop
    def adjacent(self,other):
        return (len(self.keys)==32 and self.cold and other.cold and
                0<other.keys[0]-self.keys[-1]<=4)

class Window:
    def __init__(self,lane,tiles,broker,merge=True,ordered=False):
        self.lane=lane
        self.broker=broker
        self.merge=merge
        self.ordered=ordered
        self.todo=deque(tiles)
        self.tail=sum(t.prefetched for t in tiles)
        self.total=len(tiles)
        self.left=len(tiles)
        self.free=sorted(range(lane.depth))
        self.base=[z.data_ptr() for z in lane.slots]
        self.active=[]
        self.ready=deque()
        self.signal=Event()
        self.out_of_order=self.blocked=self.merged=self.saved=0
        self.started=0
        self.early=False
        self.idx=0
        assert not lane.work and len(self.base)==lane.depth
        self.fill()
    def notify(self,_):
        self.signal.set()
    def fill(self):
        l=self.lane
        while self.free and self.todo:
            tile=self.todo.popleft()
            tile.slot=i=self.free.pop(0)
            items=[tile]
            if l.recipe.get('vector') and tile.cold and not tile.put and all(k==-1 for k in tile.origin) and all(k==-1 for k in tile.save):
                tile.vector=True
                assert self.base[i] not in l.length_by_addr
                l.length_by_addr[self.base[i]]=0
            if not tile.vector and self.merge and self.todo and self.free and tile.adjacent(self.todo[0]):
                j=self.free[0]
                if j==i+1 and self.base[j]==self.base[i]+32*PAGE:
                    add=self.todo.popleft()
                    add.slot=self.free.pop(0)
                    items.append(add)
                    self.merged+=1
            future=None
            if not tile.cold and tile.prefetched and l.staged is not None:
                from dma import spans
                tile.dma=spans(l,tile)
            if tile.dma is not None:
                assert len(items)==1 and not tile.put and not tile.hits
                # A direct upload uses the guarded prefetch slab, never this slot.
                self.free.insert(0,i)
                tile.slot=-1
            elif len(tile.hits)<len(tile.keys):
                pool=l.pool if tile.cold else l.copy_pool
                events=[l.sent[t.slot] for t in items if l.sent[t.slot] is not None]
                event=None if not events else events[0] if len(events)==1 else Reuse(events)
                ids=[k%4096 for t in items for k in t.keys]
                origin=[o for t in items for o in t.origin]
                save=[s for t in items for s in t.save]
                future=pool.submit(l.readers.read,l.layer,self.base[i],l.host.data.data_ptr(),
                                   len(l.host.data),ids,origin,save,event)
                future.add_done_callback(self.notify)
            self.active.append((items,future))
    def recycle(self,tile):
        # The caller has recorded sent[slot]. Incomplete DMA is waited on by
        # the next producer of this slot, never by the dispatch thread.
        i=tile.slot
        if i<0:
            assert tile.dma is not None
        elif not self.free or i>self.free[-1]:self.free.append(i)
        else:
            self.free.append(i);self.free.sort()
        self.fill()
        # Do not reclaim the pinned prefetch slab until its last upload has
        # an event on the transfer stream. Future readers wait for that event.
        if self.lane.staged is not None and self.left<=8 and self.tail==0 and not self.early:
            self.lane.kick(self.lane.layer+1)
            self.early=True
    def pop(self,block):
        if self.ready:return self.take()
        if not self.active:return None
        start=now()
        blocked=False
        l=self.lane
        while True:
            self.signal.clear()
            count=0;pick=-1
            # Only take a ready batch past a blocked batch of the SAME
            # routed head. The logical row offsets never depend on dequeue order.
            bypass=getattr(self,'p0_movable',False)
            first_head=self.active[0][0][0].head
            for i,(items,f) in enumerate(self.active):
                if i and bypass and (items[0].head!=first_head or items[-1].head!=first_head):break
                if f is None or f.done():
                    count+=len(items)
                    if pick<0:pick=i
                if self.ordered and (not bypass or pick>=0 or items[-1].head!=first_head):break
            if pick>=0:break
            if not block:return None
            if not blocked:self.broker.hint(l.d,True,0)
            blocked=True
            if not self.signal.wait(timeout=45):
                raise TimeoutError('No weight batch completed in 45 s')
        items,f=self.active.pop(pick)
        cold=items[0].cold
        if pick:self.out_of_order+=1
        self.broker.hint(l.d,False,count-len(items))
        if f is not None:
            calls,total,miss,busy=f.result()
            end=now()
            l.stats['jobs']+=1
            if not blocked:l.stats['already_ready']+=1
            if blocked:self.blocked+=1
            # Exclude always-ready selection overhead from actual queue stalls.
            if blocked:
                l.probe.wait(start,end,cold)
                l.stats['wait_worker_s']+=end-start
                l.stats['wait_disk_s' if cold else 'wait_copy_s']+=end-start
            l.stats['ReadFile']+=calls
            l.stats['returned_bytes']+=total
            l.stats['disk_pages']+=miss
            l.stats['payload_bytes']+=miss*PAGE
            l.stats['read_and_pack_s']+=busy
        self.ready.extend(items)
        return self.take()
    def take(self):
        t=self.ready.popleft()
        if hasattr(self,'p0_batches'):self.p0_batches.append(t.ordinal)
        self.left-=1
        self.tail-=int(t.prefetched)
        if self.lane.staged is None and self.left<=8 and self.tail==0 and not self.early:
            self.lane.kick(self.lane.layer+1)
            self.early=True
        return t
    def finish(self):
        if hasattr(self,'p0_batches'):
            assert sorted(self.p0_batches)==list(range(self.total))
            self.lane.probe.info.update(routed_rows=self.p0_rows,p0_reordered=sum(i!=v for i,v in enumerate(self.p0_batches)))
        assert not self.left and not self.active and not self.todo and not self.ready and not self.tail
        assert self.free==list(range(self.lane.depth))
        self.lane.probe.info.update(tiles=self.total,bypasses=self.out_of_order,
                                    blocked=self.blocked,merged=self.merged)
