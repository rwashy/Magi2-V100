"""In-memory NVRTC compilation and launches on the caller's torch stream."""
from common import *
import ctypes as c
P=c.c_void_p
I=c.c_int
def ok(r):
    if r:raise RuntimeError('CUDA or NVRTC status '+str(r))
class Ops:
    def __init__(self,wmma=False):
        cuda=c.WinDLL('nvcuda')
        lib=c.WinDLL(str(Path(torch.__file__).parent/'lib/nvrtc64_120_0.dll'))
        self.cuda=cuda
        prog=P()
        src=(ROOT/'volta.cu').read_bytes()
        flags=[b'--gpu-architecture=sm_70']
        names=['expand4','actrot']
        if wmma:
            src+=b'\n'+(ROOT/'int4_wmma.cu').read_bytes()
            flags.append(('--include-path='+str(Path(os.environ['CUDA_PATH'])/'include')).encode())
            names.append('direct')
        ok(lib.nvrtcCreateProgram(c.byref(prog),src,b'volta.cu',0,None,None))
        status=lib.nvrtcCompileProgram(prog,len(flags),(c.c_char_p*len(flags))(*flags))
        if status:
            n=c.c_size_t();lib.nvrtcGetProgramLogSize(prog,c.byref(n))
            buf=c.create_string_buffer(n.value);lib.nvrtcGetProgramLog(prog,buf);raise RuntimeError(buf.value)
        n=c.c_size_t()
        ok(lib.nvrtcGetCUBINSize(prog,c.byref(n)))
        binary=c.create_string_buffer(n.value)
        ok(lib.nvrtcGetCUBIN(prog,binary))
        ok(lib.nvrtcDestroyProgram(c.byref(prog)))
        self.f={}
        self.modules=[]
        for d in range(torch.cuda.device_count()):
            with torch.cuda.device(d):
                torch.empty(1,device=d)
                module=P()
                ok(cuda.cuModuleLoadData(c.byref(module),binary))
                self.modules.append(module)
                for name in names:
                    fn=P()
                    ok(cuda.cuModuleGetFunction(c.byref(fn),module,name.encode()))
                    self.f[d,name]=fn
    def launch(self,name,count,*args):
        dev=torch.cuda.current_device()
        assert all(v.device.index==dev for v in args if isinstance(v,torch.Tensor))
        params=[P(v.data_ptr()) if isinstance(v,torch.Tensor) else I(v) for v in args]
        a=(P*len(params))(*map(c.addressof,params))
        ok(self.cuda.cuLaunchKernel(self.f[dev,name],(count+255)//256,1,1,256,1,1,0,
                                   P(torch.cuda.current_stream().cuda_stream),a,None))
    def unpack(self,fmt,data):
        q,sc=data
        assert fmt==FMT and q.dtype==torch.int8 and sc.dtype==torch.float32
        assert q.stride(-1)==sc.stride(-1)==1 and q.stride(-2)==q.size(-1)
        assert sc.shape==q.shape[:-1] and q.ndim in (2,3)
        cols=q.size(-1)
        rows=q.numel()//cols
        out=torch.empty((*q.shape[:-1],2*cols),device=q.device,dtype=torch.float16)
        self.launch('expand4',q.numel(),q,sc,out,cols,rows,q.size(-2),q.stride(0) if q.ndim==3 else 0,
                    sc.stride(0) if q.ndim==3 else 0)
        return out
    def rotate(self,x,pair=False):
        assert x.dtype==torch.float16
        x=x.contiguous()
        width=x.size(-1)//(2 if pair else 1)
        assert width%256==0
        y=x.new_empty((*x.shape[:-1],width))
        self.launch('actrot',y.numel(),x,y,width,int(pair))
        return y

