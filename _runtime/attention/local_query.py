from geometry import B,K
"""Local Q, global KV. Global sparse allocation and compensation kept at original shapes."""
import ctypes as c
from pathlib import Path
import time,math,torch
from twins import stamp
from dynamic import make
from geometry import N,COLS
from integration import V,SCALE,P
from precise import Precise,ROWS

from geometry import CUT
assert 0<CUT<V<N and CUT%128==0
class Stripe:
    def __init__(self):
        self.lib=[c.CDLL(str(Path(__file__).parent/'build'/f'{key}.dll')) for key in ('rowq','rowmass')]
        self.att,self.comp=[x.forward for x in self.lib]
        for fn in (self.att,self.comp):
            fn.argtypes=[P]*5+[c.c_int]*3+[P,c.c_float,P]
            fn.restype=c.c_int
        self.finish=self.lib[1].combine_rows
        self.finish.argtypes=[P]*5+[c.c_int,c.c_int,c.c_int,c.c_float,P]
        self.finish.restype=c.c_int

    def part(self,op,layer,step,head,q,k,v,sinks,stats,record):
        d=q.device.index
        offset=0 if d else CUT//128
        n=len(q)
        video=CUT if d else V-CUT
        assert q.shape==(CUT if d else N-CUT,16,128) and k.shape==v.shape==(N,2,128)
        assert q.stride()==(8192,128,1) and q.device==k.device==v.device==sinks.device
        assert op.recipe=='floor' and isinstance(op.comp,Precise)
        a=stamp()
        host=time.perf_counter()
        qm,q2=[stats[:,j,head:head+16].contiguous().transpose(0,1) for j in (0,1)]
        kt=k[:V].view(B,128,2,128)
        km=kt.mean(1,dtype=torch.float32).transpose(0,1)
        risk=torch.linalg.vector_norm(kt,dim=1,dtype=torch.float32).square_().mul_(1/128).transpose(0,1)
        risk=risk.sub_(km.square()).clamp_min_(0).mean(-1)
        score=torch.bmm(qm.reshape(2,(8*B),128),km.transpose(1,2)).reshape(16,B,B).mul_(SCALE)
        ids,centers,gain,mask,details=make(score,risk,layer,step,op.cut)
        del score
        ku,vu=[z.transpose(0,1).contiguous() for z in (k,v)]
        raw=torch.empty((n,16,128),device=d,dtype=torch.float16)
        lse=torch.empty((16,n),device=d,dtype=torch.float32)
        b=stamp()
        ready=time.perf_counter()
        stream=torch.cuda.current_stream().cuda_stream
        assert ids.stride(1)==COLS and ids.is_contiguous()
        rc=self.att(*[x.data_ptr() for x in (q,ku,vu,raw,lse)],n,8192,N,
                    ids[0,offset].data_ptr(),SCALE,stream)
        if rc:raise RuntimeError(('stripe',rc))
        mid=stamp()
        launch=time.perf_counter()
        del ids,ku,vu
        nk=V//ROWS
        tile=lambda x:x[:V].view(nk,ROWS,2,128)
        kc=tile(k).mean(1,dtype=torch.float32).transpose(0,1).contiguous()
        vc=tile(v).mean(1,dtype=torch.float32).transpose(0,1).contiguous()
        var=torch.linalg.vector_norm(tile(k),dim=1,dtype=torch.float32).square_().mul_(1./ROWS).transpose(0,1)
        var.sub_(kc.square()).clamp_min_(0.)
        shift=torch.bmm(q2.reshape(2,(8*B),128),var.transpose(1,2)).mul_(.5/128).clamp_(0.,.5).mul_(1./SCALE)
        shift.view(16,B,B,2).masked_fill_(mask.unsqueeze(-1),-1.e8)
        kc,vc=kc.half(),vc.half()
        extra=torch.empty((16,video),device=d,dtype=torch.float32)
        sink=sinks.float().contiguous()
        u=time.perf_counter()
        selected_shift=shift.view(16,B,nk)[:,offset:offset+video//128].contiguous()
        rc=self.comp(*[x.data_ptr() for x in (q,kc,vc,q,extra)],video,8192,nk,selected_shift.data_ptr(),SCALE,stream)
        if rc:raise RuntimeError(('blend',rc))
        z=time.perf_counter()
        rc=self.finish(*[x.data_ptr() for x in (q,raw,lse,sink,extra)],8192,n,video,math.log(ROWS),stream)
        if rc:raise RuntimeError(('fuse',rc))
        if n>video:op.ops.correct(raw[video:],(lse.T[video:]-sink).sigmoid(),q[video:])
        end=stamp()
        # Each global group has two disjoint ranges. Retain the historical head owner for
        # the 160 global allocation records. Both ranges are included in the layer wall times.
        if record:
            op.records.append(details)
            op.timing.append((d,a,mid,end))
            op.pending.append((layer,d,head,centers,gain,a,b))
            op.host.append(dict(layer=layer,head=head,gpu=op.mapping[d],prepare=ready-host,launch=launch-ready,
                finish=time.perf_counter()-launch,detail=dict(moments=u-launch,complement=z-u,blend=time.perf_counter()-z)))
        return details

    def run(self,pipe,att,main,side,sinks,rec):
        fn=att.fn
        assert len(fn.timing)%4==0 and len(fn.timing)//4%40==rec['i']
        layer=rec['i']
        step=rec['step']
        begin=stamp()
        qs=[main[0][CUT:],side[0]]
        kv=[main[1:], [x.new_empty(N,8,128) for x in side[1:]]]
        stats=[q.new_empty(B,2,64,128,dtype=torch.float32) for q in qs]
        streams=[torch.cuda.current_stream(d) for d in (0,1)]
        loc=[slice(CUT,N),slice(0,CUT)]
        vid=[slice(CUT//128,B),slice(0,CUT//128)]
        with torch.cuda.device(1):
            for a,x in zip(kv[1],side[1:]):a[:CUT].copy_(x)
        before=sum(l.wire_bytes for l in pipe.link)
        ready=[s.record_event() for s in streams]
        if pipe.mode=='X':
            pipe.exact.send(pipe,kv,loc,ready,rec)
        else:
            for d in (0,1):
                pipe.link[d].transfer([(x[loc[d]],y[loc[d]]) for x,y in zip(kv[d],kv[1-d])],ready[d],ready[1-d])
        # Reductions keep the same head group width and reduction dimension as the old path.
        for d in (1,0):
            with torch.cuda.device(d):
                rows=len(qs[d]) if d else V-CUT
                for head in (0,16,32,48):
                    sl=slice(head,head+16)
                    t=qs[d][:rows,sl].view(-1,128,16,128)
                    stats[d][vid[d],0,sl].copy_(t.mean(1,dtype=torch.float32))
                    stats[d][vid[d],1,sl].copy_(torch.linalg.vector_norm(t,dim=1,dtype=torch.float32).square_().mul_(1/128))
        ready=[s.record_event() for s in streams]
        arrived=[None,None]
        def bits(x):return x.view(torch.float16).view(len(x),-1,128)
        for d in (0,1):
            src,dst=[bits(stats[j][vid[d]]) for j in (d,1-d)]
            arrived[1-d]=pipe.link[d].transfer([(src,dst)],ready[d],ready[1-d])
        starts,ends=[None,None],[None,None]
        for d in (0,1):
            streams[d].wait_event(arrived[d])
            streams[d].wait_stream(pipe.link[d].send)
            with torch.cuda.device(d):starts[d]=stamp()
        actual=sum(l.wire_bytes for l in pipe.link)-before
        rec.update(transmitted_B=actual,send_B=actual+sinks[1].nbytes,receive_B=0,
                   moments_B=stats[0].nbytes,host_ring_B=pipe.pinned,layout='local_query')
        if pipe.mode!='X':assert actual==N*16*256+stats[0].nbytes
        att.forward+=rec['send_B']
        # Launch the same head group on both devices, with no per-group rendezvous.
        for head in (32,48,0,16):
            j=head//8
            for d in (1,0):
                with torch.cuda.device(d):
                    self.part(fn,layer,step,head,qs[d][:,head:head+16],*[t[:,j:j+2] for t in kv[d]],
                              sinks[d][head:head+16],stats[d],d==head//32)
                if head==32 and d==0 and hasattr(fn,'after_primary'):
                    fn.after_primary()
        for d in (1,0):
            with torch.cuda.device(d):ends[d]=stamp()
        att.units.append((begin,starts[0],ends[0],stamp(),starts[1],ends[1]))
        att.widths.append([16,16])
