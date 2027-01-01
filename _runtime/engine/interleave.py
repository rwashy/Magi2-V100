"""Exact, bounded interleaving on Windows V100.
Independent GPU compute streams never rendezvous until the original head join.
"""
from collections import deque
from time import perf_counter as now
import torch
from broker import Broker
from expert_balance import WorkBroker,weigh
from governor import active
from measure_lane import Metered
from scheduler import ScheduledLane
from overlap import PAGE
from window import Window,Tile

class Expanded:
    """Expose FP16 views to the original native/BMM/loop dispatcher unchanged."""
    def __init__(self,ops):
        self.rotate=ops.rotate
    def unpack(self,fmt,pair):
        q,_=pair
        out=self.gate if q.size(-1)==256 else self.down
        assert q.size(-1) in (256,1024) and out.shape[:2]==q.shape[:2] and out.size(-1)==q.size(-1)*2
        return out

class Pipeline:
    def __init__(self,e,lane,depth,stages,prepare):
        self.e=e
        self.lane=lane
        self.lead=depth
        self.count=stages
        self.prepare=prepare
        assert 1<=depth and 1<=stages and depth+stages<=lane.transfer_depth
        self.seq=0
        self.ix=0
        self.transfer=deque()
        self.ready=deque()
        self.used=[None]*stages
        self.compute=torch.cuda.current_stream(lane.device)
        lane.stream.wait_stream(self.compute)
        if self.prepare:
            self.gates=torch.empty(stages,32,4096,512,device=lane.device,dtype=torch.float16)
            self.downs=torch.empty(stages,32,512,2048,device=lane.device,dtype=torch.float16)
            self.expand=torch.cuda.Stream(device=lane.device)
            self.expand.wait_stream(self.compute)
        self.num=0
    def upload(self,tile,window):
        l=self.lane
        ds=self.seq%l.transfer_depth
        self.seq+=1
        slot=tile.slot
        dst=l.devbuf[ds,:len(tile.keys)]
        buf=l.slots[slot]
        with torch.cuda.stream(l.stream):
            if l.done[ds] is not None:l.stream.wait_event(l.done[ds])
            l.probe.point('a',l.stream)
            cursor=0
            for pos,idx,n in l.runs(tile.hits):
                if cursor<pos:dst[cursor:pos].copy_(buf[cursor:pos],non_blocking=True)
                dst[pos:pos+n].copy_(l.dev.data[idx:idx+n])
                cursor=pos+n
            if cursor<len(tile.keys):dst[cursor:].copy_(buf[cursor:len(tile.keys)],non_blocking=True)
            l.sent[slot]=l.stream.record_event()
            l.probe.point('b',l.stream)
            for pos,idx,n in l.runs(tile.put):
                l.dev.data[idx:idx+n].copy_(dst[pos:pos+n])
            copied=l.stream.record_event()
        l.stats['h2d_bytes']+=PAGE*(len(tile.keys)-len(tile.hits))
        self.transfer.append((tile,ds,dst,copied))
        window.recycle(tile)
    def unpack_one(self,ops):
        l=self.lane
        tile,ds,raw,copied=self.transfer.popleft()
        k=self.ix%self.count
        self.ix+=1
        if self.prepare:
            # The caller must not enqueue more than count unconsumed banks.
            with torch.cuda.stream(self.expand):
                self.expand.wait_event(copied)
                if self.used[k] is not None:self.expand.wait_event(self.used[k])
                l.probe.point('u',self.expand)
                banks=self.e.layout(raw)
                for (q,sc),dst in zip(banks,(self.gates[k],self.downs[k])):
                    cols=q.size(-1)
                    ops.launch('expand4',q.numel(),q,sc,dst,cols,q.numel()//cols,
                               q.size(-2),q.stride(0),sc.stride(0))
                l.probe.point('v',self.expand)
                ready=self.expand.record_event()
        else:ready=copied
        self.ready.append((tile,ds,raw,k,ready))
    def pump(self,ops,window,force):
        while True:
            if self.transfer and len(self.ready)<self.count:
                self.unpack_one(ops)
            elif len(self.transfer)<self.lead and window.left:
                t=window.pop(force and not self.ready and not self.transfer)
                if t is None:break
                self.upload(t,window)
            else:break
        if force:assert self.ready
    def run(self,ops,window,features):
        l=self.lane
        assert not self.transfer and not self.ready
        decoded=Expanded(ops) if self.prepare else None
        processed=0
        while self.ready or self.transfer or window.left:
            l.probe.point('w')
            self.pump(ops,window,True)
            tile,ds,raw,k,event=self.ready.popleft()
            self.compute.wait_event(event)
            l.probe.point('r')
            token,src,routed=features[tile.head][:3]
            for j,n,lo,hi,lens in tile.spans:
                if decoded is not None:
                    decoded.gate=self.gates[k,j:j+n]
                    decoded.down=self.downs[k,j:j+n]
                if getattr(features,'compact',False):
                    assert 0<=lo<hi<=features.used and sum(lens)==hi-lo
                    self.e.new_ops.project(self.e.grouped,decoded or ops,raw[j:j+n],src.index_select(0,token[lo:hi]),lens,l.stats,routed[lo:hi])
                    features.filled+=hi-lo
                else:
                    y=self.e.grouped(decoded or ops,raw[j:j+n],src.index_select(0,token[lo:hi]),lens,l.stats)
                    routed.index_copy_(0,features[tile.head][3][lo:hi],y)
            used=self.compute.record_event()
            self.used[k]=l.done[ds]=used
            l.probe.point('d')
            processed+=1
        assert processed==window.total
        window.finish()

def build(e,trace,policy,*,workers=3,qd=5,mib=8,advance=4,banks=2,merge=True,balance=True):
    assert policy in ('fifo','rolling','interleave','stream','lead','compact','shared')
    broker=(WorkBroker if 'B' in trace.plan.get('p0_modes','') else Broker)(workers=workers,fifo=policy=='fifo',balance=balance)
    trace.other.update(readers=workers,qd=qd,mib=mib,upload_lead=advance,fp16_banks=banks,
                       prepare=policy in ('stream','interleave','lead','shared'),merge=merge,policy=policy)
    if policy in ('compact','shared'):
        from compact import Compact
        class Parent(Compact,Metered):pass
    elif policy=='lead':
        from lookthrough import Carry
        class Parent(Carry,Metered):pass
    else:Parent=Metered
    class Managed(Parent):
        def __init__(self,*a):
            super().__init__(*a)
            self.pool.shutdown()
            self.producer.shutdown()
            self.pool=broker.feed(self.d)
            self.producer=broker.feed(self.d,True)
            self.early.shape=(4,8) if policy=='lead' else (qd,mib)
            self.readers.shape=(qd,mib)
            self.stats['readers']=workers
            self.stats['qd']=qd
            self.stats['mib']=mib
            self.stats['shared_workers']=workers
            self.pipeline=None
        def acquire(self,x,gate,bias,offset):
            self.gate_t=now()
            rows=list(ScheduledLane.routes(self,x,gate,bias))
            self.route_s=now()-self.gate_t
            counts=[r[-1] for r in rows];positions=[0]*len(rows)
            assert [r[0] for r in rows]==list(range(8))
            tiles=[Tile(j,job,counts,offset,positions,self.prefetched)
                   for j,job in enumerate(self.plan(rows,8,256))]
            assert positions==[sum(c) for c in counts] and all(0<p<=8*len(x) for p in positions)
            assert not self.running
            # Keep original grouping, probabilities and destination offsets.
            broker.set_load(self.d,(self.rounds,self.layer),sum(t.origin.count(-1) for t in tiles))
            if policy in ('lead','compact','shared'):tiles=self.order_tiles(tiles)
            joint=trace.concurrent.joint if active(trace) else None
            if joint is not None:
                weights=[weigh(t) for t in tiles]
                assert all(j==t.ordinal for j,t in enumerate(tiles))
                broker.publish(self.d,(self.rounds,self.layer),sum(weights),joint.ratio[self.d],joint.hot[self.d])
            window=Window(self,tiles,broker,merge=merge,ordered=policy=='fifo')
            if joint is not None:
                window.p0_work=weights
                window.p0_batches=[]
                window.p0_rows=sum(positions)
                window.p0_movable=not any(t.put or t.hits for t in tiles)
            return rows,window
        def release_head(self):
            for k in self.prefetched:
                self.host.index.pop(k)
                self.used.discard(k)
            self.prefetched.clear()
            self.kick(self.layer+1)
            self.end_t=now()
        def close(self):
            self.pipeline=None
            super().close()
    @torch.inference_mode()
    def switched(ops,lane,x,gate,bias,offset,i):
        with torch.cuda.device(lane.device):
            if x.device!=lane.device:lane.stats['peer_inputs']+=x.nbytes+gate.nbytes+bias.nbytes
            x,gate,bias=(z.to(lane.device) for z in (x,gate,bias))
            assert i==lane.layer and offset==lane.d*8 and gate.shape==(8,256,512)
            rows,window=lane.acquire(x,gate,bias,offset)
            if lane.pipeline is None:
                lane.pipeline=Pipeline(e,lane,advance,banks,policy in ('stream','interleave','lead','shared'))
            pipe=lane.pipeline
            assert pipe.compute==torch.cuda.current_stream(lane.device)
            features=[]
            out=torch.empty_like(x)
            for h,head,prob,order,counts in rows:
                src=e.w.rotate(head)
                routed=src.new_empty(len(x)*8,512)
                features.append((order//8,src,routed,order))
            pipe.run(ops,window,features)
            # Every contribution occupies its original top-k index. The sole
            # cross-expert reduction uses the original order and FP32 expression.
            for h,head,prob,order,counts in rows:
                routed=features[h][2]
                for j in range(0,len(x),2048):
                    sl=slice(j,j+2048)
                    acc=(routed.view(len(x),8,512)[sl].float()*prob[sl,:,None]).sum(1)
                    out[sl,h].copy_(acc)
            lane.release_head()
            return out
    return Managed,switched,broker
