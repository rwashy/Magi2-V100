"""Metrics only. Transfer the completed latents to the decoder in anonymous RAM."""
import struct, hashlib, mmap, time
from geometry import N,VSHAPE,ASHAPE
from math import prod
V=prod(VSHAPE)
A=prod(ASHAPE)
SIZE=4096+(V+A)*4
sha=lambda b:hashlib.sha256(b).hexdigest()

class Observe:
    def __init__(self,plan):
        self.results=[]
        self.counts=[]
        self.plan=plan
    def monitor(self,lane):
        fn=lane.probe.route
        def route(rows):
            fn(rows)
            items=[list(z[4]) for z in rows]
            assert len(items)==8 and all(len(r)==256 and 0<sum(r)<=N*8 for r in items)
            self.counts.append([lane.rounds,lane.layer,lane.d,items])
            if hasattr(self,'guide'):self.guide.feedback(lane.rounds,lane.layer,lane.d,items)
        lane.probe.route=route
    def start(self,origin,counters,pages,progress,status,comparison):
        self.origin=origin
        self.counters=counters
        self.prev=counters()
        self.pages=pages
        self.status=status
        self.reference=comparison
        self.start_io=pages.peek()
    def end_step(self,i,video,audio,elapsed,vt,at):
        assert i==len(self.results) and len(self.counts)==72*(i+1)
        assert video.numel()==V and audio.numel()==A
        p=self.counters()
        d={k:p[k]-v for k,v in self.prev.items()}
        self.prev=p
        page=self.pages.delta(self.start_io)
        self.start_io=page['after']
        v=video.cpu().numpy()
        a=audio.cpu().numpy()
        h=0 if self.plan.get('series') else i
        row=dict(step=i+1,video=sha(v.tobytes()),audio=sha(a.tobytes()),elapsed=elapsed,
                 vt=vt[h:h+2].tolist(),at=at[h:h+2].tolist(),system_disk=d,paging=page,wall=time.perf_counter()-self.origin,
                 video_rms=float((v**2).mean()**.5),audio_rms=float((a**2).mean()**.5))
        if i==0:
            for k,t in [('video','vt'),('audio','at')]:
                assert self.reference['coefficients'][k]==row[t]
                if not self.plan.get('recipe'):assert self.reference[k]['hash']==row[k]
        self.results.append(row)
        direct=sum(x['returned_bytes'] for rows in self.audit for x in rows[i*36:(i+1)*36])
        struct.pack_into('=dQQ',self.status,20,elapsed,direct,d['read_bytes'])
        struct.pack_into('=I',self.status,16,i+1)
    def deliver(self,v,a,tag):
        with mmap.mmap(-1,SIZE,tagname=tag+'final') as bank:
            assert bank[:5]==bytes(5)
            bank[4096:4096+4*V]=v.numpy().tobytes()
            bank[4096+4*V:]=a.numpy().tobytes()
            bank[:5]=b'READY'
