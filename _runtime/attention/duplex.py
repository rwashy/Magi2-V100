"""Half-head exchange for non-peer SM70, using two bounded pinned rings.

A slot belongs to one source. Source packs only the required heads, then D2H.
Destination waits on the matching event before H2D and scatters using its own
stream. Source cannot reuse the slot until the destination finishes. Never
synchronize an entire GPU or depend on implicit peer-copy stream barriers.
"""
import torch

def stamp():
    e=torch.cuda.Event(enable_timing=True)
    e.record()
    return e

class Link:
    def __init__(self,d,depth=2,chunk=16):
        self.d=d
        self.depth=depth
        self.window=chunk*2**19 # FP16 elements
        self.send=torch.cuda.Stream(device=d)
        self.recv=torch.cuda.Stream(device=1-d)
        self.host=torch.empty(depth,self.window,dtype=torch.half,pin_memory=True)
        self.buf=torch.empty_like(self.host,device=d)
        self.tmp=torch.empty_like(self.host,device=1-d)
        self.free=[None]*depth
        self.used=0
        self.bytes=0
        self.wire_bytes=0
        self.send.wait_stream(torch.cuda.current_stream(d))
        self.recv.wait_stream(torch.cuda.current_stream(1-d))
    def transfer(self,pairs,ready,available,codec=None,int4=False,small=False,pair=False):
        self.send.wait_event(ready)
        self.recv.wait_event(available)
        for src,dst in pairs:
            assert src.shape==dst.shape and src.dtype==dst.dtype==torch.float16
            assert src.device.index==self.d and dst.device.index==1-self.d
            assert src.stride()[-2:]==dst.stride()[-2:]==(128,1)
            width=src.size(1)*128
            step=self.window//width
            for lo in range(0,len(src),step):
                a=src[lo:lo+step]
                b=dst[lo:lo+step]
                n=a.numel()
                slot=self.used%self.depth
                self.used+=1
                self.bytes+=n*2
                groups=n//128
                words=groups*(28 if pair else 20 if small else 17 if int4 else 33 if codec else 64)
                self.wire_bytes+=words*4
                host=self.host[slot].view(torch.int32)[:words] if codec else self.host[slot,:n].view_as(a)
                with torch.cuda.stream(self.send):
                    if self.free[slot] is not None:self.send.wait_event(self.free[slot])
                    if codec:
                        chunk=self.buf[slot].view(torch.int32)[:words]
                        codec.launch('qt' if pair else 'qr' if small else 'q4' if int4 else 'q8',groups*(128 if small or pair else 32),a,chunk,groups,a.size(1),a.stride(0)//128)
                    else:
                        chunk=self.buf[slot,:n].view_as(a)
                        chunk.copy_(a)
                    host.copy_(chunk,non_blocking=True)
                    sent=self.send.record_event()
                with torch.cuda.stream(self.recv):
                    self.recv.wait_event(sent)
                    if codec:
                        chunk=self.tmp[slot].view(torch.int32)[:words]
                        chunk.copy_(host,non_blocking=True)
                        codec.launch('dqt' if pair else 'dqr' if small else 'dq4' if int4 else 'dq8',groups*(128 if small or pair else 32),chunk,b,groups,b.size(1),b.stride(0)//128)
                    else:
                        chunk=self.tmp[slot,:n].view_as(b)
                        chunk.copy_(host,non_blocking=True)
                        b.copy_(chunk)
                    self.free[slot]=self.recv.record_event()
        return self.recv.record_event()

class Duplex:
    def __init__(self,depth=2,chunk=16):
        self.link=[Link(d,depth,chunk) for d in (0,1)]
        self.mode='E'
        self.pinned=sum(q.host.nbytes for q in self.link)
    def half(self,main,side,aux,cut,h,producers,allocated,back=False):
        # Both reads and writes use disjoint head slices. No exposed partial
        # output may be reused on the default stream before its receive fence.
        outgoing=[[],[]]
        for pos,(left,right,both) in enumerate(zip(main,side,aux,strict=True)):
            part=16 if not pos else 2
            x=slice(h*part,(h+1)*part)
            y=slice((2+h)*part,(3+h)*part)
            if back:
                outgoing[0].append((left[:cut,x],right[:,x]))
                outgoing[1].append((both[cut:,x],left[cut:,y]))
            else:
                outgoing[0].append((left[cut:,y],both[cut:,x]))
                outgoing[1].append((right[:,x],left[:cut,x]))
        received=[None,None]
        for d in (0,1):
            lossy=self.active in 'QIJR' or (back and self.active=='O')
            received[1-d]=self.link[d].transfer(outgoing[d],producers[d],allocated[1-d],self.codec if lossy else None,self.active=='I',self.active=='J',self.active=='R')
        return received
    def feed(self,main,side,aux,cut,allocated,tiles):
        # The destination prefix/suffix is disjoint from the originating
        # projections. Each tile's event protects its final Q/K/V writes.
        before=sum(l.bytes for l in self.link)
        arrivals=[None,None]
        starts=[None,None]
        for j in range(max(map(len,tiles))):
            for d in (0,1):
                if j>=len(tiles[d]):continue
                start,end,fence=tiles[d][j]
                if j==0:assert start==0
                else:assert start==tiles[d][j-1][1]
                pairs=[]
                for i,(p,r,b) in enumerate(zip(main,side,aux)):
                    half=32 if i==0 else 4
                    # Q fills one 16 MiB slot for each graph. Batch four
                    # adjacent K/V strips to avoid many very small DMA jobs.
                    if i and j%4!=3 and j+1<len(tiles[d]):continue
                    lo=start if not i else tiles[d][j-j%4][0]
                    sl=slice(lo,end) if d else slice(cut+lo,cut+end)
                    pairs.append((r[sl,:half],p[sl,:half]) if d else (p[sl,half:],b[sl]))
                link=self.link[d]
                arrivals[1-d]=link.transfer(pairs,fence,allocated[1-d])
                if j==0:
                    with torch.cuda.stream(link.send):starts[d]=stamp()
        assert tiles[0][-1][1]==len(main[0])-cut and tiles[1][-1][1]==cut
        return arrivals,before,starts
    def attention(self,att,main,side,aux,sinks,cut,rec,early=None):
        assert torch.cuda.current_device()==0
        self.active=('Z' if 26<=rec['i']<=34 else 'J') if self.mode=='H' else self.mode
        ready=[torch.cuda.current_stream(d).record_event() for d in (0,1)]
        # Input halves may stream ahead of the other device's projection.
        begin=stamp()
        if hasattr(self,'tap') and rec['i'] in self.tap.sample_at:
            assert early is None
            self.tap.ring.execute(self,rec['i'],False,main,side,aux,cut)
        wire0=sum(x.wire_bytes for x in self.link)
        if early is None:
            initial=sum(l.bytes for l in self.link)
            incoming=[self.half(main,side,aux,cut,h,ready,ready) for h in (0,1)]
        else:
            rx,initial,_=early
            incoming=[rx,rx]
        moved=sum(l.bytes for l in self.link)-initial
        assert moved==len(main[0])*40*128*2
        rec['send_B']=moved+sinks[1].nbytes
        att.forward+=rec['send_B']
        streams=[torch.cuda.current_stream(d) for d in (0,1)]
        ends=[[None,None] for _ in range(2)]
        begins=[None,None]
        # Preserve the existing Sparse.group ordering. The second inbound half
        # can overlap the first flash group. Return the first half while the
        # second group is still in flight on each device.
        for d,inputs in ((1,aux),(0,main)):
            q,k,v=inputs
            with torch.cuda.device(d):
                for h in (0,1):
                    streams[d].wait_event(incoming[h][d])
                    if h==0:begins[d]=stamp()
                    sl=slice(h*16,h*16+16)
                    kv=slice(h*2,h*2+2)
                    att.fn.group(q[:,sl],k[:,kv],v[:,kv],sinks[d][sl],q[:,sl])
                    ends[h][d]=stamp()
        if hasattr(self,'tap') and rec['i'] in self.tap.sample_at:
            self.tap.ring.execute(self,rec['i'],True,main,side,aux,cut)
        # Each destination is independent of the receiver's current flash:
        # helper writes side's left half, main writes main's right half.
        for h in (0,1):
            out=self.half(main[:1],side[:1],aux[:1],cut,h,ends[h],ready,back=True)
        side[0][:,32:].copy_(aux[0][:cut])
        if early is None:
            rec['transmitted_B']=sum(x.wire_bytes for x in self.link)-wire0
            assert rec['transmitted_B']==len(main[0])*256*(72*28 if self.active=='R' else 72*20 if self.active=='J' else 72*17 if self.active=='I' else 40*(33 if self.active=='Q' else 64)+32*(33 if self.active in 'OQ' else 64))//64
        rec['receive_B']=sum(l.bytes for l in self.link)-initial-moved
        assert rec['receive_B']==len(main[0])*32*128*2
        att.reverse+=rec['receive_B']
        for d,s in enumerate(streams):
            s.wait_event(out[d])
            # Sources and destinations are allocated on their default stream.
            # Keep all originals live until the final DMA reader has drained.
            s.wait_stream(self.link[d].send)
        rec.update(host_ring_B=self.pinned,layout='duplex16')
        att.units.append((begin,begins[0],ends[1][0],stamp(),begins[1],ends[1][1]))
        att.widths.append([16,16])
