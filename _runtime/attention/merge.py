"""Projector kernels compiled in memory. Enable only after bitwise and timing controls."""
from pathlib import Path
import torch,ctypes as c
from kernels import Ops,P,ok
class Merge:
    launch=Ops.launch
    def __init__(self,mode=0):
        self.mode=mode
        self.cuda=c.WinDLL('nvcuda')
        lib=c.WinDLL(str(Path(torch.__file__).parent/'lib/nvrtc64_120_0.dll'))
        prog=P()
        ok(lib.nvrtcCreateProgram(c.byref(prog),Path(__file__).with_suffix('.cu').read_bytes(),b'merge.cu',0,None,None))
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
                for name in ('blend',):
                    f=P()
                    ok(self.cuda.cuModuleGetFunction(c.byref(f),mod,name.encode()))
                    self.f[d,name]=f
    def reduce(self,x,p,y,mode=None):
        n=len(x)
        assert x.shape==(n,8,512) and p.shape==(n,8) and y.shape==(n,512)
        assert x.dtype==y.dtype==torch.float16 and p.dtype==torch.float32
        assert x.is_contiguous() and p.is_contiguous() and y.stride(1)==1
        assert not y.stride(0)%4 and not y.data_ptr()%8 and not x.data_ptr()%8
        self.launch('blend',n*128,x,p,y,n,y.stride(0)//4,self.mode if mode is None else mode)
    @torch.inference_mode()
    def check(self,n):
        matches=set(range(7))
        report=[]
        for d in (0,1):
            with torch.cuda.device(d):
                rand=torch.Generator(device=d).manual_seed(7891+d)
                for rows in sorted({2048,n%2048 or 2048}):
                    inp=torch.randn(rows,8,512,generator=rand,device=d,dtype=torch.half)
                    p=torch.rand(rows,8,generator=rand,device=d)
                    dest=torch.empty(rows,8,512,device=d,dtype=torch.half)[:,3]
                    ref=(inp.float()*p[:,:,None]).sum(1).half().view(torch.short)
                    diffs=[]
                    for mode in range(7):
                        self.reduce(inp,p,dest,mode)
                        diff=int((dest.view(torch.short)!=ref).sum())
                        diffs.append(diff)
                        if diff:matches.discard(mode)
                    report.append([d,rows,diffs])
        assert len(matches)==1,report
        self.mode=matches.pop()
        return dict(mode=self.mode,calibration=report)
