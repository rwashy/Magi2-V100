"""Fused V100 projections for the v3 execution path."""
import torch
from torch.nn import functional as F
from projection_ops import Proj
from geometry import N,TEXT,STEPS,VIDEO,AUDIO
class Fusion:
    def __init__(self,s,choice):
        self.s=s
        if choice!='enabled':raise ValueError('Unexpected fusion configuration')
        self.mode=0
        self.op=Proj(self.mode)
        self.enabled=set(('mhc', 'pre', 'qkv', 'gate'))
        self.calls=0
    def rms(self,x,sl):
        return self.op.norm(x)
    def attention(self,a,x,rope,ctx,options):
        s=self.s
        n=len(x)
        self.calls+=1
        if getattr(self,'local',None) is not None:
            return self.twin.run(a,x,self.local,rope,ctx,options)
        assert n==N and x.is_contiguous() and list(ctx.sizes)==[VIDEO,AUDIO,TEXT] and ctx.valid==n
        assert a.q_norm.eps==a.k_norm.eps==a.pre_norm.eps==1.e-6
        assert a.pre_norm.num_modality==a.q_norm.num_modality==a.k_norm.num_modality==1
        # schedule.forward already verified the identity permutation.
        assert options.token_chunk==256 and a.linear_qkv.matrix.rotated and a.linear_proj.matrix.rotated
        gates=x.new_empty((n,64),dtype=torch.float32)
        q=x.new_empty((n,64,128))
        k=x.new_empty((n,8,128))
        v=torch.empty_like(k)
        w=a.linear_qkv.weight_for(0,x.device)
        f=self.op
        for sl,kind,sizes in s.chunks(ctx.sizes,options.token_chunk):
            rows=x[sl];b=len(rows)
            if 'pre' in self.enabled:y=f.norm(rows,a.pre_norm.weight)
            else:
                y=s.fast_rms_norm(rows,a.pre_norm.weight.view(-1),a.pre_norm.eps,a.pre_norm.out_dtype or x.dtype)
                if y is None:y=a.pre_norm(rows,sizes)
            gates[sl].copy_(a.linear_g(y.float(),sizes).sigmoid_())
            z=s.rotate(y)
            raw=F.linear(z,w)
            del z
            raw=a.linear_qkv.v3.add(raw,y)
            if 'qkv' in self.enabled:f.qkv(raw,a.q_norm.weight,a.k_norm.weight,rope[sl],q[sl],k[sl],v[sl])
            else:
                qr,kr,vr=raw.split((8192,1024,1024),-1)
                q[sl]=s.m.apply_rope(a.q_norm(qr.reshape(-1,64,128),sizes),rope[sl])
                k[sl]=s.m.apply_rope(a.k_norm(kr.reshape(-1,8,128),sizes),rope[sl])
                v[sl]=vr.reshape(-1,8,128)
                del qr,kr,vr
            del y,raw
        del w,rows
        out=s.m.attention_with_sinks(q,k,v,a.sinks,ctx.valid,reuse_query=True)
        del q,k,v
        w=a.linear_proj.weight_for(0,x.device)
        for sl,kind,sizes in s.chunks(ctx.sizes,options.token_chunk):
            z=out[sl];b=len(z)
            if 'gate' in self.enabled:part=f.gate(z,gates[sl])
            else:part=z.float().mul_(gates[sl,:,None]).flatten(1).half()
            rot=s.rotate(part)
            torch.mm(rot,w.T,out=x[sl])
            a.linear_proj.v3.add(x[sl],part)
            del rot,part
        return x
