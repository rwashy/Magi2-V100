"""One initialized model, a list of same-condition policies. No changing arithmetic."""
import ctypes as c
from pathlib import Path
import json,hashlib
import torch
from geometry import N,MAX_SHIFT,ROWS
D=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def admit(m):
    if m!="f190":raise ValueError("Unsupported GQA mode")
    code=190
    dll="mix.dll"
    sig=digest(D/'build'/dll)
    fn=c.CDLL(str(D/'build'/dll)).forward
    fn.argtypes=[c.c_void_p]*5+[c.c_int]*3+[c.c_void_p,c.c_float,c.c_void_p,c.c_int,c.c_void_p]
    fn.restype=c.c_int
    return fn,code,sig

def enable(trace,attention,bench,engine):
    plan=trace.plan
    modes=plan['qgroup']
    balance=trace.pipe.balance
    if any(m!='f190' for m in modes):raise ValueError('Unsupported GQA mode')
    # Device and stream are both part of the key. No alias between active queues.
    work={}
    steps=[dict(mode=m,mid=0,edge=0,alloc=0,reuse=0) for m in modes]
    report=trace.other['p1']=dict(calls=steps,carry=[],reused=[],buffers_B=0)
    extras={m:admit(m) for m in set(modes) if m.startswith('f')}
    report['pipe_hashes']={m:v[2] for m,v in extras.items()}
    def invoke(edge,args):
        step=trace.step
        assert 1<=step<=len(modes)
        row=steps[step-1]
        m=row['mode']
        row['edge' if edge else 'mid']+=1
        if edge:
            assert args[5]==N and args[7]==0
            args=(*args[:7],N,*args[8:])
        assert args[7]==N and args[-1]==torch.cuda.current_stream().cuda_stream
        key=(torch.cuda.current_device(),args[-1])
        if key not in work:
            work[key]=torch.empty(16*ROWS,device=key[0],dtype=torch.int32)
            row['alloc']+=1
            report['buffers_B']+=work[key].nbytes
        else:row['reuse']+=1
        f,code,_=extras[m]
        if not edge:trace.other['gqa_kernel']['calls']+=1
        return f(*args,code,work[key].data_ptr())
    attention.fn.call=lambda *args:invoke(True,args)
    balance.att=lambda *args:invoke(False,args)
    # Observe the identities of model, CPU preloader, FFN and QKV graphs and
    # their backing tensors. Only booleans, not addresses, go into the log.
    def identity():
        a=trace.concurrent.devices
        b=trace.fusion.twin.op
        return (id(engine),id(bench),id(engine.src),*(id(v.graph) for v in a),
                *(id(g) for v in b for g in v.graph),*(v.x.data_ptr() for v in [*a,*b]),
                *(v.w.data_ptr() for v in b),*(v.data_ptr() for z in a for v in z.w))
    start=identity()
    if len(modes)>1:
        # Only immutable, per-layer side weights for this loaded model.
        # Avoid retaining FP16 projections, FFN outputs or expert branches.
        side=trace.fusion.twin.op[1]
        side.memo={}
        side.max_bytes=160*2**20
        side.resident_B=0
        side.reused_B=0
    original_plan=balance.plan
    last={}
    def schedule(rec):
        if balance.trial!=rec['step']:
            assert identity()==start
            report['reused'].append(dict(step=rec['step'],same_objects=True,retained_from_previous=bool(last)))
            if last and plan.get('qcarry'):
                # Start the next interval using the previous *early layers*.
                # The late-layer tail mix may be very different. Never inherit
                # token indices, gates, residuals, masks or numerical outputs.
                prior=sorted(last.items())[:5]
                target=sorted(a[1][0] for a in prior)[len(prior)//2]
                limit=min(MAX_SHIFT,2048)
                seed=max(-MAX_SHIFT,min(MAX_SHIFT,limit+max(-1024,min(1024,target-limit))))
                assert seed%128==0
                balance.trial=rec['step']
                balance.drift=0.
                balance.shift=seed
                balance.tail=32
                report['carry'].append(dict(step=rec['step'],from_rows=target,start=seed))
            last.clear()
        ret=original_plan(rec)
        last[rec['i']]=(rec['moved_rows'],rec['tail_heads'])
        return ret
    balance.plan=schedule
    def verify():
        if len(modes)>1:
            report.update(cached_B=side.resident_B,reused_B=side.reused_B,side_layers=len(side.memo))
        assert len(report['reused'])==len(steps)
        assert all(z['mid']==288 and z['edge']==16 for z in steps)
        assert len(report['carry'])==(len(steps)-1 if plan.get('qcarry') else 0)
    return verify
