"""SM70 transmission kernels for opt-in experimental execution and isolated probes."""
from pathlib import Path
import torch,ctypes as c
from kernels import Ops,P,I,ok
class Wire:
    launch=Ops.launch
    def __init__(self,mode=0):
        self.mode=mode
        self.cuda=c.WinDLL('nvcuda')
        lib=c.WinDLL(str(Path(torch.__file__).parent/'lib/nvrtc64_120_0.dll'))
        prog=P()
        ok(lib.nvrtcCreateProgram(c.byref(prog),(Path(__file__).with_suffix('.cu').read_bytes()+b'\n'+Path(__file__).with_name('robust.cu').read_bytes()+b'\n'+Path(__file__).with_name('exact.cu').read_bytes()+b'\n'+Path(__file__).with_name('choices.cu').read_bytes()+b'\n'+Path(__file__).with_name('heads.cu').read_bytes()),b'wire.cu',0,None,None))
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
                for name in ('bitset_blocks','unroll_blocks','seal_heads','emit_heads','take_heads','emit','take','compact','restore','q8','dq8','q4','dq4' ,'qr','dqr','qt','dqt'):
                    f=P()
                    ok(self.cuda.cuModuleGetFunction(c.byref(f),mod,name.encode()))
                    self.f[d,name]=f
