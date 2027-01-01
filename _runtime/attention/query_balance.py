from geometry import B,K
"""Balanced global GQA. Rows may migrate for attention only. No expert or sparsity prediction."""
from pathlib import Path
import ctypes as c, math, time
import torch
from twins import stamp
from geometry import N,ROWS,COLS
from integration import V,SCALE,P
from precise import ROWS as M
from dynamic import make,budget
from local_query import CUT
from wire import Wire
T=N-V
from geometry import WORDS,MAX_SHIFT
assert T>0 and M==64 and 0<CUT<V and CUT%128==0
def bits(x):
    assert x.is_contiguous()
    return x.view(torch.half).view(-1,1,128)
def link(pipe,d,pairs,ready,available):
    return pipe.link[d].transfer(pairs,ready,available)
class Balance:
    def __init__(self):
        self.modules=[c.CDLL(str(Path(__file__).parent/'build'/f'{key}.dll')) for key in ('rowq','rowmass')]
        self.att,self.comp=[x.forward for x in self.modules]
        for fn in (self.att,self.comp):
            fn.argtypes=[P]*5+[c.c_int]*3+[P,c.c_float,P]
            fn.restype=c.c_int
        self.finish=self.modules[1].combine_rows
        self.finish.argtypes=[P]*5+[c.c_int,c.c_int,c.c_int,c.c_float,P]
        self.finish.restype=c.c_int
        self.op=Wire()
        self.trial=None
        self.pending=None

    def plan(self,rec):
        assert self.pending is None
        if self.trial!=rec['step']:
            self.trial=rec['step']
            self.shift=min(MAX_SHIFT,2048)
            self.tail=32
            self.drift=0.
        rec.update(moved_rows=self.shift,tail_heads=self.tail,query_cut=CUT+self.shift)
        return max(self.shift,0)+T

    def collect(self,rec):
        row,timing,extra=self.pending
        assert rec is row
        self.pending=None
        duration=lambda a,b:a.elapsed_time(b)
        join=rec.pop('_return',None)
        rec.update(return_owner=None,return_ms=0.,ready_lag_ms=0.,first_lag_ms=0.,return_heads=[],return_bytes=[],overlap_rows=0,return_feedback_ms=0.)
        if join:
            d=join['owner']
            late=duration(*join['fence'])
            rec.update(return_owner=d,return_ms=late,return_heads=join['heads'],return_bytes=join['bytes'],overlap_rows=join['overlap_rows'])
            if join['events']:
                start,end=timing[d]
                lag=lambda e:start.elapsed_time(e)-duration(start,end)
                rec.update(ready_lag_ms=lag(join['events'][-1]),first_lag_ms=lag(join['events'][0]))
        main,aux=[duration(*x) for x in timing]
        rec.update(primary_ms=main,helper_ms=aux,skew_ms=main-aux)
        if rec.get('compute_feedback'):
            for d in (0,1):
                for key in ('selection','expand','raw','bias','comp'):
                    rec[key+str(d)+'_ms']=sum(duration(a,b) for dev,name,a,b in extra if dev==d and name==key)
            # Only the main and compensation kernels are used for feedback.
            # Remote packet waits, setup and allocator delays are not compute.
            main,aux=[sum(rec[k+str(d)+'_ms'] for k in ('raw','comp')) for d in (0,1)]
            for d,wall in enumerate((rec['primary_ms'],rec['helper_ms'])):
                # Exposed work contains in-stream setup and visible dependency
                # stalls. Background work overlapping a kernel is not charged twice.
                raw=sum(rec[k+str(d)+'_ms'] for k in ('raw','comp'))
                rec[f'exposed{d}_ms']=max(0.,wall-raw)
                for label in ('kv','packet','index','async','join'):
                    rec[f'{label}{d}_ms']=sum(duration(a,b) for device,name,a,b in extra if device==d and name==label)
                start=timing[d][0]
                intervals=lambda label:[(start.elapsed_time(a),start.elapsed_time(b)) for device,name,a,b in extra if device==d and name in label]
                rec[f'hidden{d}_ms']=sum(max(0.,min(v,y)-max(u,x)) for u,v in intervals(('kv','index')) for x,y in intervals(('raw','comp')))
            if rec.get('overlap'):
                # Damp transients from Windows queue submission. Never migrate
                # the full dependency stall as if it scaled with video rows.
                adjust=.60*max(-40.,min(40.,rec['exposed0_ms']-rec['exposed1_ms']))
                main+=adjust*.5
                aux-=adjust*.5
                rec['adjust_ms']=adjust
            if rec.get('early_return'):
                # Charge only exposed receiver waits to the producer. Long waits
                # can include queue jitter. Cap the adjustment to avoid overshoot.
                sign=1 if rec['return_owner']==1 else -1
                charge=sign*min(32.,.50*max(0.,rec['return_ms']-1.))
                main+=charge*.5
                aux-=charge*.5
                rec['return_feedback_ms']=charge
                # Clip transient spikes and slow directional reversals.
                self.drift=.48*self.drift+.52*max(-65.,min(65.,main-aux))
                inc=round(.60*self.drift*V/(2*(main+aux))/128) if abs(self.drift)>9 else 0
                self.shift+=128*min(9,max(-9,inc))
            else:
                self.drift=.30*self.drift+.70*(main-aux)
                inc=round(.76*self.drift*V/(2*(main+aux))/128) if abs(self.drift)>8 else 0
                self.shift+=128*min(14,max(-14,inc))
            # A quarter of the dense tail costs roughly B/median sparse video rows.
            # Use hysteresis to avoid oscillating around a head-group boundary.
            med=budget(rec['i'],rec['step'],self.bp)[0]
            unit=128*round((T/4)*B/(med+12)/128)
            while self.shift < 0 and self.tail>0:
                self.tail-=16
                self.shift+=unit
            while self.tail<32 and self.shift>=unit+640:
                self.tail+=16
                self.shift-=unit
            self.shift=max(-MAX_SHIFT,min(MAX_SHIFT,self.shift))
            rec['next_shift']=self.shift
            return
        self.drift=.35*self.drift+.65*(main-aux)
        # Moving a block increases one duration and decreases the other. Estimate
        # the local ms per row from both streams. Ignore sub-percent fluctuations.
        inc=round(.65*self.drift*V/(2*(main+aux))/128)
        inc=max(-10,min(10,inc)) if abs(self.drift)>8 else 0
        self.shift=max(0,min(MAX_SHIFT,self.shift+128*inc))
        if self.shift>=3840 and self.drift>25:self.tail=48
        if self.shift<2304 and self.drift<-20:self.tail=32
        rec['next_shift']=self.shift
        for d in (0,1):
            for key in ('selection','expand','raw','bias','comp'):
                rec[key+str(d)+'_ms']=sum(duration(a,b) for dev,name,a,b in extra if dev==d and name==key)

    def prepare(self,qm,k,v,layer,step,share):
        kt=k[:V].view(B,128,2,128)
        km=kt.mean(1,dtype=torch.float32).transpose(0,1)
        risk=torch.linalg.vector_norm(kt,dim=1,dtype=torch.float32).square_().mul_(1/128).transpose(0,1)
        risk=risk.sub_(km.square()).clamp_min_(0).mean(-1)
        score=torch.bmm(qm.contiguous().transpose(0,1).reshape(2,(8*B),128),km.transpose(1,2)).reshape(16,B,B).mul_(SCALE)
        ids,centers,gain,mask,details=make(score,risk,layer,step,self.bp)
        del score
        nk=V//M
        tile=lambda x:x[:V].view(nk,M,2,128)
        kc=tile(k).mean(1,dtype=torch.float32).transpose(0,1).contiguous()
        vc=tile(v).mean(1,dtype=torch.float32).transpose(0,1).contiguous()
        var=torch.linalg.vector_norm(tile(k),dim=1,dtype=torch.float32).square_().mul_(1./M).transpose(0,1)
        var.sub_(kc.square()).clamp_min_(0.)
        pack=None
        if share:
            assert mask.stride()==(B*(B+1),(B+1),1)
            pack=ids.new_empty(16,B,WORDS)
            self.op.launch('bitset_blocks',16*B*32,mask,pack,16*B,B,WORDS)
        return ids,mask,(kc.half(),vc.half(),var.contiguous(),pack),(centers,gain,details)

    def stage(self, dev, h, kv, offset, video, n, info, incoming, events):
        # Allocate all retained buffers on their consuming stream. Its ready event
        # protects reuse of old storage, and it rejoins before any data are consumed.
        ids,mask,(_,_,_,pack),_=info
        blocks=video//128
        remote=ids is None
        if remote:
            ids=torch.empty((16,ROWS,COLS),device=dev,dtype=torch.int32)
            mask=torch.empty((16,blocks,B),device=dev,dtype=torch.bool)
        else:
            mask=mask[:,offset:offset+blocks]
        j=h//8
        out=[t.new_empty(2,N,128) for t in kv]
        stream=self.setup[dev]
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            a=stamp()
            for dst,t in zip(out,kv):dst.copy_(t[:,j:j+2].transpose(0,1))
            b=stamp()
            if remote:
                ids[:,offset:offset+blocks,K:]=torch.arange(K,COLS,device=dev,dtype=torch.int32)
                stream.wait_event(incoming)
            c=stamp()
            if remote:self.op.launch('unroll_blocks',16*blocks*32,pack,ids,mask,blocks,offset,ROWS,COLS,B,WORDS)
            if n>video:
                ids[:,offset+blocks:offset+blocks+(n-video+127)//128]=torch.arange(COLS,device=dev,dtype=torch.int32)
            done=stamp()
        events.extend([(dev,'kv',a,b),(dev,'packet',b,c),(dev,'index',c,done),(dev,'async',a,done)])
        return ids,mask,*out,done

    def issue(self,pipe,layer,step,streams,select,kv,split,tail,events):
        # Submit both metadata exchanges while neither device is behind a long
        # flash kernel. No dependency on completion of another device's attention.
        if not hasattr(self,'setup'):self.setup=[torch.cuda.Stream(device=d) for d in (0,1)]
        groups={}
        for base in (0,16):
            for d in (1,0):
                h=base+32*d
                with torch.cuda.device(d):info=select(d,h)
                groups[d,h]=(info,None)
            for d in (1,0):
                h=base+32*d
                src=groups[d,h][0][2]
                dst=tuple(torch.empty_like(x,device=1-d) for x in src)
                arrived=link(pipe,d,[(bits(a),bits(b)) for a,b in zip(src,dst)],
                             streams[d].record_event(),streams[1-d].record_event())
                groups[1-d,h]=((None,None,dst,None),arrived)
        staged={}
        for base,other in ((0,1),(16,0),(16,1)):
            for d in (1,0):
                h=base+32*((1-d) if other else d)
                rows=split if d else V-split
                n=rows+T if (h<tail)==bool(d) else rows
                with torch.cuda.device(d):
                    staged[d,h]=self.stage(d,h,kv[d],0 if d else split//128,rows,n,*groups[d,h],events)
        return groups,staged

    def compute(self,fn,head,q,k,v,sink,info,offset,video,record,events,staged=None):
        dev=q.device.index
        start=stamp()
        t=time.perf_counter()
        ids,mask,(kc,vc,var,pack),meta=info
        blocks=video//128
        n=len(q)
        assert n in (video,video+T) and q.stride()==(8192,128,1)
        if staged is not None:
            ids,mask,ku,vu,fence=staged
            torch.cuda.current_stream().wait_event(fence)
            events.append((dev,'join',start,stamp()))
        else:
            if ids is None:
                ids=torch.empty((16,ROWS,COLS),device=dev,dtype=torch.int32)
                ids[:,offset:offset+blocks,K:]=torch.arange(K,COLS,device=dev,dtype=torch.int32)
                mask=torch.empty((16,blocks,B),device=dev,dtype=torch.bool)
                self.op.launch('unroll_blocks',16*blocks*32,pack,ids,mask,blocks,offset,ROWS,COLS,B,WORDS)
            else:
                mask=mask[:,offset:offset+blocks]
            if n>video:
                ids[:,offset+blocks:offset+blocks+(n-video+127)//128]=torch.arange(COLS,device=dev,dtype=torch.int32)
            ku,vu=[z.transpose(0,1).contiguous() for z in (k,v)]
        raw=q.new_empty((n,16,128))
        lse=q.new_empty((16,n),dtype=torch.float)
        stream=torch.cuda.current_stream().cuda_stream
        b=stamp()
        ready=time.perf_counter()
        rc=self.att(*[x.data_ptr() for x in (q,ku,vu,raw,lse)],n,8192,N,
                    ids[0,offset].data_ptr(),SCALE,stream)
        if rc:raise RuntimeError(('rowq',rc))
        mid=stamp()
        launch=time.perf_counter()
        del ids,ku,vu
        # Every Q second moment and correction dot product is computed by
        # exactly one GPU. Only its assigned rows pass through the second GEMM.
        q2=torch.linalg.vector_norm(q[:video].view(blocks,128,16,128),dim=1,dtype=torch.float32).square_().mul_(1/128).transpose(0,1)
        shift=torch.bmm(q2.reshape(2,blocks*8,128),var.transpose(1,2)).mul_(.5/128).clamp_(0.,.5).mul_(1./SCALE)
        shift.view(16,blocks,B,2).masked_fill_(mask.unsqueeze(-1),-1.e8)
        extra=q.new_empty((16,video),dtype=torch.float32)
        sink=sink.float().contiguous()
        bias=stamp()
        u=time.perf_counter()
        rc=self.comp(*[x.data_ptr() for x in (q,kc,vc,q,extra)],video,8192,V//M,shift.data_ptr(),SCALE,stream)
        if rc:raise RuntimeError(('rowmass',rc))
        z=time.perf_counter()
        rc=self.finish(*[x.data_ptr() for x in (q,raw,lse,sink,extra)],8192,n,video,math.log(M),stream)
        if rc:raise RuntimeError(('fuse',rc))
        if n>video:fn.ops.correct(raw[video:],(lse.T[video:]-sink).sigmoid(),q[video:])
        end=stamp()
        events.extend([(dev,'expand',start,b),(dev,'raw',b,mid),(dev,'bias',mid,bias),(dev,'comp',bias,end)])
        if record:
            centers,gain,details=meta
            return (details,(dev,start,mid,end),(head,centers,gain,start,b),
                    dict(head=head,gpu=fn.mapping[dev],prepare=ready-t,launch=launch-ready,finish=time.perf_counter()-launch,
                        detail=dict(moments=u-launch,complement=z-u,blend=time.perf_counter()-z)))
    def run(self,pipe,att,main,side,sinks,rec):
        fn=att.fn
        layer,step=rec['i'],rec['step']
        assert fn.recipe=='floor' and self.pending is None
        assert len(fn.timing)%4==0 and len(fn.timing)//4%40==layer
        self.bp=fn.cut
        shared=pipe.mode in ('B','C','T','U','P','V','L','M','N','K')
        split,tail=rec['query_cut'],rec['tail_heads']
        begin=stamp()
        q=[main[0][split:],side[0]]
        assert len(q[1])==max(CUT,split)+T and split%128==0
        kv=[main[1:], [x.new_empty(N,8,128) for x in side[1:]]]
        stats=[x.new_empty(B,64,128,dtype=torch.float32) for x in q]
        streams=[torch.cuda.current_stream(d) for d in (0,1)]
        loc=[slice(CUT,N),slice(0,CUT)]
        vid=[slice(CUT//128,B),slice(0,CUT//128)]
        with torch.cuda.device(1):
            for a,x in zip(kv[1],side[1:]):a[:CUT].copy_(x)
        before=sum(l.wire_bytes for l in pipe.link)
        ready=[s.record_event() for s in streams]
        # Only the few migrated queries are sent. Their results return in the same order.
        owner=int(split<CUT)
        assert not owner or not tail
        move=[(main[0][V:,:tail],side[0][split:,:tail])] if tail else []
        if owner:move.append((side[0][split:CUT],main[0][split:CUT]))
        if split>CUT:move.append((main[0][CUT:split],side[0][CUT:split]))
        for d in (0,1):
            pairs=[(x[loc[d]],y[loc[d]]) for x,y in zip(kv[d],kv[1-d])]
            link(pipe,d,pairs+(move if d==owner else []),ready[d],ready[1-d])
        for d in (1,0):
            with torch.cuda.device(d):
                x=side[0][:CUT] if d else main[0][CUT:V]
                for h in (0,16,32,48):
                    target=stats[d][vid[d],h:h+16]
                    target.copy_(x[:,h:h+16].view(-1,128,16,128).mean(1,dtype=torch.float32))
        ready=[s.record_event() for s in streams]
        arrived=[None,None]
        for d in (0,1):
            sl=slice(32*(1-d),32*(2-d)) if shared else slice(None)
            a,b=[stats[j][vid[d],sl].view(torch.float16).view(len(stats[j][vid[d]]),-1,128) for j in (d,1-d)]
            arrived[1-d]=link(pipe,d,[(a,b)],ready[d],ready[1-d])
        starts,ends=[None]*2,[None]*2
        for d in (0,1):
            streams[d].wait_event(arrived[d])
            streams[d].wait_stream(pipe.link[d].send)
            with torch.cuda.device(d):starts[d]=stamp()
        times=[]
        def select(d,h):
            a=stamp()
            j=h//8
            info=self.prepare(stats[d][:,h:h+16],kv[d][0][:,j:j+2],kv[d][1][:,j:j+2],layer,step,shared)
            times.append((d,'selection',a,stamp()))
            return info
        pipeline=rec.get('early_return',False)
        join=dict(owner=owner,rows=abs(split-CUT),heads=[],events=[],bytes=[])
        deferred=[]
        def submit(d,part,launch,h):
            link(pipe,d,part,launch,ready[owner])
            arrival=torch.cuda.Event(enable_timing=True)
            arrival.record(pipe.link[d].recv)
            join['events'].append(arrival)
            join['heads'].append(h)
            join['bytes'].append(sum(a.nbytes for a,b in part))
        results={}
        if rec.get('overlap'):
            groups,staged=self.issue(pipe,layer,step,streams,select,kv,split,tail,times)
            for base in (0,16):
                for other in (False,True):
                    for d in (1,0):
                        h=base+32*(1-d if other else d)
                        j=h//8
                        with torch.cuda.device(d):
                            rows=split if d else V-split
                            n=rows+T if (h<tail)==bool(d) else rows
                            record=self.compute(fn,h,q[d][:n,h:h+16],kv[d][0][:,j:j+2],kv[d][1][:,j:j+2],
                                sinks[d][h:h+16],groups[d,h][0],0 if d else split//128,rows,not other,times,staged.pop((d,h),None))
                            if pipeline and move and d==1-owner:
                                # Q has been overwritten by its complete attention result.
                                # Return the corresponding disjoint head columns directly.
                                part=[(b[:,h:h+16],a[:,h:h+16]) for a,b in move if h<a.size(1)]
                                if part:
                                    launch=stamp()
                                    if pipe.mode=='N':
                                        deferred.append((d,part,launch,h))
                                    elif pipe.mode!='K':
                                        submit(d,part,launch,h)
                            if record:results[h]=record
                            if d==0 and not other and base==0 and hasattr(fn,'after_primary'):fn.after_primary()
            assert not staged
            for item in deferred:submit(*item)
            if pipe.mode=='K' and move:
                submit(1-owner,[(b,a) for a,b in move],streams[1-owner].record_event(),-1)
            for d in (0,1):
                if not (pipeline and move and d==1-owner):streams[d].wait_stream(pipe.link[d].send)
            del groups
        else:
            for base in (0,16):
                own=[None,None];remote=[None,None]
                for d in (1,0):
                    with torch.cuda.device(d):own[d]=select(d,base+32*d)
                if shared:
                    for d in (1,0):
                        src=own[d][2]
                        dst=tuple(torch.empty_like(x,device=1-d) for x in src)
                        remote[1-d]=(None,None,dst,None)
                        arrived[1-d]=link(pipe,d,[(bits(a),bits(b)) for a,b in zip(src,dst)],
                            streams[d].record_event(),streams[1-d].record_event())
                for other in (False,True):
                    for d in (1,0):
                        h=base+32*(1-d if other else d)
                        j=h//8
                        with torch.cuda.device(d):
                            if other and shared:streams[d].wait_event(arrived[d])
                            info=own[d] if not other else (remote[d] if shared else select(d,h))
                            rows=split if d else V-split
                            n=rows+T if (h<tail)==bool(d) else rows
                            record=self.compute(fn,h,q[d][:n,h:h+16],kv[d][0][:,j:j+2],kv[d][1][:,j:j+2],
                                              sinks[d][h:h+16],info,0 if d else split//128,rows,not other,times)
                            if record:results[h]=record
                            if d==0 and not other and base==0 and hasattr(fn,'after_primary'):fn.after_primary()
                            del info
                if shared:
                    # Sender fences also protect allocator reuse of the centroid packets.
                    for d in (0,1):streams[d].wait_stream(pipe.link[d].send)
                    del src,dst
                del own,remote
        for h in (32,48,0,16):
            details,timing,meta,log=results[h]
            fn.records.append(details)
            fn.timing.append(timing)
            fn.pending.append((layer,h//32,*meta))
            fn.host.append(dict(layer=layer,**log))
        for d in (1,0):
            with torch.cuda.device(d):ends[d]=stamp()
        # Main Q for moved rows is never used after its initial send. The
        # return stream may fill it while the primary finishes its own groups.
        if move:
            if pipeline:
                assert join['events'] and sum(join['bytes'])==sum(a.nbytes for a,b in move)
                rec['_return']=join
                # A raw attention-only caller must wait before inspecting Q.
                # The real executor postpones this fence until the affected tiles.
                if not rec.get('defer_projection'):
                    with torch.cuda.device(owner):
                        a=stamp()
                        streams[owner].wait_event(join['events'][-1])
                        join.update(fence=(a,stamp()),overlap_rows=0)
            else:
                done=link(pipe,1-owner,[(b,a) for a,b in move],ends[1-owner],ready[owner])
                with torch.cuda.device(owner):
                    a=stamp()
                    streams[owner].wait_event(done)
                    rec['_return']=dict(owner=owner,fence=(a,stamp()),overlap_rows=0,heads=[-1],bytes=[sum(x.nbytes for x,y in move)],events=[])
            streams[1-owner].wait_stream(pipe.link[1-owner].send)
        actual=sum(l.wire_bytes for l in pipe.link)-before
        transfer=sum(a.nbytes for a,b in move)
        qm=B*(32 if shared else 64)*128*4
        packet=4*(16*B*WORDS*4+2*K*128*8) if shared else 0
        assert actual==N*16*256+qm+packet+2*transfer,(actual,qm,packet,transfer)
        rec.update(transmitted_B=actual,send_B=actual-transfer+sinks[1].nbytes,receive_B=transfer,
            migrated_B=2*transfer,moments_B=qm,shared_B=packet,host_ring_B=pipe.pinned,
            layout='balanced_query',selection_groups=4 if shared else 8)
        att.forward+=rec['send_B']
        att.reverse+=transfer
        att.units.append((begin,starts[0],ends[0],stamp(),starts[1],ends[1]))
        att.widths.append([16,16])
        self.pending=(rec,list(zip(starts,ends)),times)
