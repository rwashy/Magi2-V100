"""FP32 residual reductions on Volta, no materialized wide post tensors."""
import ctypes as c
from pathlib import Path
import torch
from kernels import Ops,P,I,ok

class Wide:
    launch=Ops.launch
    def __init__(self):
        self.cuda=c.WinDLL('nvcuda')
        lib=c.WinDLL(str(Path(torch.__file__).parent/'lib/nvrtc64_120_0.dll'))
        prog=P()
        ok(lib.nvrtcCreateProgram(c.byref(prog),Path(__file__).with_name('streams.cu').read_bytes(),b'streams.cu',0,None,None))
        try:
            code=lib.nvrtcCompileProgram(prog,1,(c.c_char_p*1)(b'--gpu-architecture=sm_70'))
            n=c.c_size_t()
            if code:
                lib.nvrtcGetProgramLogSize(prog,c.byref(n))
                buf=c.create_string_buffer(n.value);lib.nvrtcGetProgramLog(prog,buf)
                raise RuntimeError(buf.value)
            ok(lib.nvrtcGetCUBINSize(prog,c.byref(n)))
            buf=c.create_string_buffer(n.value)
            ok(lib.nvrtcGetCUBIN(prog,buf))
        finally:ok(lib.nvrtcDestroyProgram(c.byref(prog)))
        self.f={};self.modules=[]
        for d in range(torch.cuda.device_count()):
            with torch.cuda.device(d):
                torch.empty(1,device=d)
                mod=P()
                ok(self.cuda.cuModuleLoadData(c.byref(mod),buf))
                self.modules.append(mod)
                for op in ('mix','correct'):
                    fn=P()
                    ok(self.cuda.cuModuleGetFunction(c.byref(fn),mod,op.encode()))
                    self.f[d,op]=fn
    def mix(self,s,matrix,out,gate=None,order=0):
        n=len(s)
        assert s.shape==(n,4,6144) and out.shape==(n,6144) and 0<n<174762
        assert matrix.shape==((n,4) if gate is None else (n,4,4))
        if gate is not None:assert gate.shape==(n,4)
        args=(s,matrix,out,matrix if gate is None else gate)
        assert all(z.is_contiguous() and z.dtype==torch.float16 for z in args)
        self.launch('mix',n*6144,*args,int(gate is not None),order)
    def correct(self,raw,mass,dest):
        n,h,w=raw.shape
        assert raw.is_contiguous() and mass.shape==(n,h) and mass.dtype==torch.float32
        assert raw.shape==dest.shape and raw.dtype==dest.dtype==torch.float16
        assert dest.stride()[1:]==(128,1) and h%2==0 and w==128 and n*dest.stride(0)<2**32
        self.launch('correct',n*h*w,raw,mass.contiguous(),dest,h,dest.stride(0))

def project(s,ops,branch,streams,sizes,step,order):
    # Preserve RMS reduction, FP32 GEMM and per-modality slice boundaries.
    n=len(streams)
    pre=streams.new_empty(n,4)
    post=torch.empty_like(pre)
    logits=streams.new_empty(n,4,4,dtype=torch.float32)
    x=streams.new_empty(n,6144)
    for sl,_,counts in s.chunks(sizes,step):
        xn=ops.projector.rms(streams[sl].flatten(1),sl)
        h=branch.proj(xn,counts)+branch.bias
        del xn
        a,b,c=h.split([4,4,16],dim=-1)
        pre[sl]=torch.sigmoid(a).to(streams.dtype)
        post[sl]=(2*torch.sigmoid(b)).to(streams.dtype)
        logits[sl]=c.view(-1,4,4)
    ops.mix(streams,pre,x,order=order)
    res=torch.empty_like(logits,dtype=streams.dtype)
    for src,dst in zip(logits.split(16384),res.split(16384)):dst.copy_(branch.sinkhorn(src))
    return post,res,x
