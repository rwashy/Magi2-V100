"""Projector kernels compiled in memory. Enable only after bitwise and timing controls."""
from pathlib import Path
import torch,ctypes as c
from kernels import Ops,P,ok
class Proj:
    launch=Ops.launch
    def __init__(self,mode=0):
        self.mode=mode
        self.cuda=c.WinDLL('nvcuda')
        lib=c.WinDLL(str(Path(torch.__file__).parent/'lib/nvrtc64_120_0.dll'))
        prog=P()
        ok(lib.nvrtcCreateProgram(c.byref(prog),Path(__file__).with_suffix('.cu').read_bytes(),b'projection_ops.cu',0,None,None))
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
                for name in ('qkv','gated','square','normalized','prenorm'):
                    f=P()
                    ok(self.cuda.cuModuleGetFunction(c.byref(f),mod,name.encode()))
                    self.f[d,name]=f
    def qkv(self,raw,aq,ak,r,q,k,v,mode=None,dbg=None):
        n=len(raw)
        assert raw.is_contiguous() and raw.shape==(n,10240) and r.shape in ((n,96),(n,128)),(raw.shape,raw.stride(),r.shape)
        assert r.dtype==aq.dtype==ak.dtype==torch.float32 and r.is_contiguous() and aq.numel()==ak.numel()==128
        assert q.shape==(n,64,128) and k.shape==v.shape==(n,8,128)
        assert all(z.is_contiguous() and z.dtype==torch.float16 for z in (raw,q,k,v))
        assert aq.is_contiguous() and ak.is_contiguous() and v.data_ptr()%8==raw.data_ptr()%8==0
        if mode is not None:assert 10<=mode<20 and dbg.shape==(n,72) and dbg.dtype==torch.float32 and dbg.is_contiguous()
        else:assert 0<=self.mode<10
        self.launch('qkv',n*80*32,raw,aq,ak,r,q,k,v,n,self.mode if mode is None else mode,dbg if dbg is not None else aq,r.shape[1])
    def gate(self,x,g):
        assert x.shape==(len(x),64,128) and g.shape==(len(x),64)
        assert x.dtype==torch.half and g.dtype==torch.float32 and x.is_contiguous() and g.is_contiguous()
        y=torch.empty_like(x)
        self.launch('gated',x.numel(),x,g,y)
        return y.flatten(1)
    def norm(self,x,w=None):
        assert x.is_contiguous() and x.dtype==torch.half and x.ndim==2 and len(x)<=1024
        assert x.shape[1]==(24576 if w is None else 6144)
        sq=torch.empty_like(x,dtype=torch.float32)
        self.launch('square',x.numel(),x,sq)
        inv=torch.rsqrt(sq.mean(-1)+1.e-6)
        if w is None:
            self.launch('normalized',x.numel(),x,inv,sq)
            return sq
        assert w.dtype==torch.float32 and w.is_contiguous() and w.numel()==6144
        ret=torch.empty_like(x)
        self.launch('prenorm',x.numel(),x,inv,w,ret)
        return ret
