"""Volta field-wise staging. Only tiles without cache updates may use the table path."""
from pathlib import Path
import ctypes as c
import sys
import torch
from kernels import ok,P,I
from overlap import PAGE
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'vector_io'))
from vectorio import Readers as VectorReader,SIZE
assert SIZE==56*2**20
class Fields:
    def __init__(self):
        self.cuda=c.WinDLL('nvcuda')
        lib=c.WinDLL(str(Path(torch.__file__).parent/'lib/nvrtc64_120_0.dll'))
        prog=P()
        ok(lib.nvrtcCreateProgram(c.byref(prog),(here/'planes.cu').read_bytes(),b'planes.cu',0,None,None))
        try:
            opts=[b'--gpu-architecture=sm_70']
            if lib.nvrtcCompileProgram(prog,len(opts),(c.c_char_p*len(opts))(*opts)):
                n=c.c_size_t();lib.nvrtcGetProgramLogSize(prog,c.byref(n))
                buf=c.create_string_buffer(n.value);lib.nvrtcGetProgramLog(prog,buf)
                raise RuntimeError(buf.value)
            n=c.c_size_t();ok(lib.nvrtcGetCUBINSize(prog,c.byref(n)))
            buf=c.create_string_buffer(n.value);ok(lib.nvrtcGetCUBIN(prog,buf))
        finally:ok(lib.nvrtcDestroyProgram(c.byref(prog)))
        self.fn=[];self.mod=[]
        for d in range(torch.cuda.device_count()):
            with torch.cuda.device(d):
                mod=P();fn=P()
                ok(self.cuda.cuModuleLoadData(c.byref(mod),buf))
                ok(self.cuda.cuModuleGetFunction(c.byref(fn),mod,b'from_fields'))
                self.fn.append(fn);self.mod.append(mod)
    def unpack(self,src,n,gate,down,table):
        d=torch.cuda.current_device()
        assert 1<=n<=32 and src.dtype==torch.uint8 and src.is_contiguous()
        assert gate.dtype==down.dtype==torch.float16 and gate.is_contiguous() and down.is_contiguous()
        assert src.device==gate.device==down.device==torch.device('cuda',d)
        assert gate.shape[1:]==(4096,512) and down.shape[1:]==(512,2048) and n<=min(len(gate),len(down))
        assert src.nbytes>=(SIZE if table else n*PAGE)
        assert src.data_ptr()%4==0 and gate.data_ptr()%16==down.data_ptr()%16==0
        args=(P(src.data_ptr()),P(gate.data_ptr()),P(down.data_ptr()),I(int(table)))
        arr=(P*4)(*map(c.addressof,args))
        ok(self.cuda.cuLaunchKernel(self.fn[d],1536,n,1,256,1,1,0,P(torch.cuda.current_stream().cuda_stream),arr,None))
    def close(self):
        for d,mod in enumerate(self.mod):
            with torch.cuda.device(d):ok(self.cuda.cuModuleUnload(mod))
        self.fn.clear();self.mod.clear()
