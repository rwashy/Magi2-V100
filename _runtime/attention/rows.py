"""Projector kernels compiled in memory. Enable only after bitwise and timing controls."""
from pathlib import Path
import torch,ctypes as c
from kernels import Ops,P,I,ok
class Kernels:
    launch=Ops.launch
    def __init__(self,mode=0):
        self.mode=mode
        self.cuda=c.WinDLL('nvcuda')
        lib=c.WinDLL(str(Path(torch.__file__).parent/'lib/nvrtc64_120_0.dll'))
        prog=P()
        ok(lib.nvrtcCreateProgram(c.byref(prog),Path(__file__).with_suffix('.cu').read_bytes(),b'rows.cu',0,None,None))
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
                for name in ('wide_norm','small_norm','sink'):
                    f=P()
                    ok(self.cuda.cuModuleGetFunction(c.byref(f),mod,name.encode()))
                    self.f[d,name]=f
    def norm(self,x,y,w=None):
        d=x.device.index
        n=len(x)
        assert x.is_contiguous() and y.is_contiguous() and x.shape==y.shape and x.dtype==torch.half
        assert d==torch.cuda.current_device()==y.device.index
        if w is None:
            assert x.shape[1]==24576 and y.dtype==torch.float32
            args=[P(x.data_ptr()),P(y.data_ptr()),I(n)]
            name='wide_norm'
        else:
            assert x.shape[1]==6144 and w.shape==(6144,) and w.device==x.device and w.dtype==torch.float32 and y.dtype==torch.half
            args=[P(x.data_ptr()),P(y.data_ptr()),P(w.data_ptr()),I(n)]
            name='small_norm'
        p=(P*len(args))(*map(c.addressof,args))
        ok(self.cuda.cuLaunchKernel(self.f[d,name],n,1,1,512 if w is None else 32,1,1,0,P(torch.cuda.current_stream().cuda_stream),p,None))
        return y
    def balance(self,logits,dst,mode):
        assert logits.is_contiguous() and dst.is_contiguous() and logits.shape==dst.shape==(len(dst),4,4)
        assert logits.dtype==torch.float and dst.dtype==torch.half
        x=torch.softmax(logits,dim=-1)+1.e-12
        self.launch('sink',len(logits),x,dst,len(dst),mode)
    @torch.inference_mode()
    def calibrate(self):
        reports=[]
        modes=set(range(9))
        self.small=True
        for d in (0,1):
            with torch.cuda.device(d):
                gen=torch.Generator(device=d).manual_seed(70211+d)
                def rand(*sizes):return torch.randn(*sizes,device=d,generator=gen)
                errors=[]
                for c in (24576,6144):
                    x=rand(256,c).half()
                    x[0].zero_();x[1]*=.0001;x[2]*=900
                    w=None if c==24576 else rand(c)
                    ref=x.float()*torch.rsqrt(x.float().square().mean(1,keepdim=True)+1.e-6)
                    if w is not None:ref=(ref*w).half()
                    y=self.norm(x,torch.empty_like(ref),w)
                    dtype=torch.int32 if w is None else torch.int16
                    errors.append(int((ref.view(dtype)!=y.view(dtype)).sum()))
                    del ref,y,x
                if errors[1]:self.small=False
                logits=rand(16384,4,4)*3.
                z=logits.softmax(-1)+1.e-12
                for _ in range(20):
                    z=z/(z.sum(-2,keepdim=True)+1.e-12)
                    z=z/(z.sum(-1,keepdim=True)+1.e-12)
                ref=z.half()
                out=torch.empty_like(ref)
                diffs=[]
                for mode in range(9):
                    self.balance(logits,out,mode)
                    diff=int((out.view(torch.short)!=ref.view(torch.short)).sum())
                    if diff:modes.discard(mode)
                    diffs.append(diff)
                reports.append(dict(norm=errors,sink=diffs))
        self.mode=next(iter(modes)) if len(modes)==1 else -1
        self.wide=not any(z['norm'][0] for z in reports)
        return dict(wide=self.wide,small=self.small,sink_mode=self.mode,checks=reports)
