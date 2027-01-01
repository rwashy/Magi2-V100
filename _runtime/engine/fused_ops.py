"""Projector kernels compiled in memory. Enable only after bitwise and timing controls."""
from pathlib import Path
import torch,ctypes as c
from kernels import Ops,P,ok
from collections import Counter
import torch.nn.functional as F
from geometry import VIDEO
from rows import Kernels
current=None

def configure(plan,e,trace):
    global current
    assert current is None
    enabled=set(plan['fused'])
    if not enabled:return
    assert enabled <= {'qkv','ffn','expert','route'} and set(plan['variants'])=={'H'}
    assert plan['profile']=='bridge' and plan['layout']=='E' and plan['experiment']=='both'
    current=Fusion()
    current.enabled=enabled
    current.norm=Kernels() if 'qkv' in enabled else None
    current.stats=[Counter(),Counter()]
    trace.other['fused_ops']=dict(enabled=sorted(enabled),stats=current.stats)
    return current

class Fusion:
    launch=Ops.launch
    def __init__(self,mode=0):
        self.mode=mode
        self.cuda=c.WinDLL('nvcuda')
        lib=c.WinDLL(str(Path(torch.__file__).parent/'lib/nvrtc64_120_0.dll'))
        prog=P()
        ok(lib.nvrtcCreateProgram(c.byref(prog),(Path(__file__).resolve().parents[1]/'attention/merge.cu').read_bytes()+b'\n'+Path(__file__).with_name('fusion.cu').read_bytes(),b'merge.cu',0,None,None))
        try:
            flags=[b'--gpu-architecture=sm_70',b'--fmad=false']
            rc=lib.nvrtcCompileProgram(prog,len(flags),(c.c_char_p*len(flags))(*flags))
            n=c.c_size_t()
            if rc:
                lib.nvrtcGetProgramLogSize(prog,c.byref(n))
                log=c.create_string_buffer(n.value);lib.nvrtcGetProgramLog(prog,log)
                raise RuntimeError(log.value)
            ok(lib.nvrtcGetCUBINSize(prog,c.byref(n)))
            buf=c.create_string_buffer(n.value);ok(lib.nvrtcGetCUBIN(prog,buf))
        finally:ok(lib.nvrtcDestroyProgram(c.byref(prog)))
        self.f={};self.modules=[]
        for d in range(torch.cuda.device_count()):
            with torch.cuda.device(d):
                torch.empty(1,device=d)
                mod=P()
                ok(self.cuda.cuModuleLoadData(c.byref(mod),buf));self.modules.append(mod)
                for name in ('shared_act','add_two','inverse_order','blend_valid','rank_score','vote','qkv_lora'):
                    f=P()
                    ok(self.cuda.cuModuleGetFunction(c.byref(f),mod,name.encode()))
                    self.f[d,name]=f

    def project(self,grouped,ops,raw,x,counts,stats,dst):
        # Keep exactly the LongProjection eligibility test. Short/padded groups
        # still use their original computation, followed by a contiguous copy.
        n=len(x)
        counter=self.stats[x.device.index]
        if 5200<n<=49152 and x.is_contiguous() and 0<len(raw)<=8 and max(counts)>2048 and min(counts)>0:
            stats['long_groups']+=1
            stats['long_tokens']+=n
            counter['direct']+=n
            grouped.base.ragged(ops,raw,x,counts,stats,target=dst)
        else:
            dst.copy_(grouped(ops,raw,x,counts,stats))
            counter['copied']+=n

    def act(self,pair,delta=None):
        n=len(pair)
        assert pair.is_contiguous() and pair.shape==(n,4096) and pair.dtype==torch.half
        if delta is not None:
            assert delta.shape==pair.shape and delta.is_contiguous() and delta.dtype==pair.dtype
        z=pair.new_empty((n,2048))
        self.launch('shared_act',z.numel(),pair,pair if delta is None else delta,z,z.numel(),2048,int(delta is not None))
        return z

    def ffn(self,layer,rows):
        assert rows%256==0
        self.stats[layer.d]['ffn_body_builds']+=1
        rot=layer.s.rotate
        gate,down,mg,md=layer.w
        a,b,c1,d=layer.a
        for x,y in zip(layer.x[:rows].split(256),layer.y[:rows].split(256)):
            rx=rot(x)
            z=self.act(F.linear(rx,gate),F.linear(F.linear(x,a),b))
            torch.mm(rot(z),down.T,out=y)
            corr=F.linear(F.linear(z,c1),d)
            z=self.act(F.linear(rx,mg))
            right=torch.mm(rot(z),md.T)
            assert y.is_contiguous() and right.is_contiguous() and corr.is_contiguous()
            self.launch('add_two',y.numel()//4,y,corr,right,y.numel()//4)

    def qkv(self,o):
        self.stats[o.d]['qkv_body_builds']+=1
        assert len(o.x)%256==0 and o.rope.is_contiguous() and o.rope.dtype==torch.float32
        for j in range(0,len(o.x),256):
            sl=slice(j,j+256)
            x=o.x[sl]
            y=self.norm.norm(x,torch.empty_like(x),o.nw)
            o.g[sl].copy_(F.linear(y.float(),o.gw).sigmoid_())
            raw=F.linear(o.s.rotate(y),o.w)
            delta=F.linear(F.linear(y,o.qa),o.qb)
            assert raw.shape==delta.shape==(256,10240) and raw.is_contiguous() and delta.is_contiguous()
            self.launch('qkv_lora',256*80*32,raw,delta,o.qw,o.kw,o.rope[sl],o.q[sl],o.k[sl],o.v[sl],256)

    def route(self,logits,bias):
        n=len(logits)
        assert logits.is_contiguous() and logits.shape==(n,256) and logits.dtype==torch.float
        assert bias.numel()==256 and bias.dtype==torch.float
        ranked=torch.empty_like(logits)
        self.launch('rank_score',ranked.numel(),logits,bias.contiguous(),ranked,ranked.numel())
        ids=ranked.topk(8,dim=-1).indices
        prob=logits.new_empty((n,8))
        tally=torch.zeros(256,device=ids.device,dtype=torch.int32)
        mandatory=torch.zeros_like(tally)
        assert ids.is_contiguous() and ids.dtype==torch.int64
        self.launch('vote',n,logits,ids,prob,tally,mandatory,n,VIDEO,1)
        self.stats[logits.device.index]['route_heads']+=1
        return ids,prob,(tally,mandatory)
