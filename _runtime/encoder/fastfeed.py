"""Isolated CPU-only encoder. Original tokenizer, HF model and arithmetic."""
import os,sys,json,struct,ctypes as C,contextlib,time
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
sys.path[:0]=[str(root/'av'/'deps'),str(root/'av')]
import torch,numpy as np,gguf,condition,psutil
from upstream import qwen_gguf as q
torch.set_num_threads(8)
from numpy._core._multiarray_umath import __cpu_features__ as cpu
if not all(cpu.get(name) for name in ('AVX2','F16C')):
    raise RuntimeError('bfpack requires CPU support for AVX2 and F16C')
unpack=C.CDLL(str(here/'bfpack.dll')).unpack
unpack.argtypes=[C.c_int,C.c_void_p,C.c_int64,C.c_void_p,C.c_int64,C.c_int]
unpack.restype=C.c_int
ref=q._decode
class Header(gguf.GGUFReader):
    # This private reader serves only GGUFWeights, which uses scalar metadata.
    # Skip allocation of unused tokenizer array objects, not the tokenizer itself.
    def _get_field_parts(self,orig_offs,raw_type):
        typ=gguf.GGUFValueType
        if raw_type!=typ.ARRAY or self.byte_order!='I':
            return super()._get_field_parts(orig_offs,raw_type)
        kind,n=struct.unpack_from('<IQ',self.data,orig_offs)
        off=orig_offs+12
        if kind==typ.STRING:
            if n>(self.data.size-off)//8:raise ValueError('invalid strings')
            for _ in range(n):
                off+=8+struct.unpack_from('<Q',self.data,off)[0]
        elif kind in self.gguf_scalar_to_np:
            off+=n*np.dtype(self.gguf_scalar_to_np[kind]).itemsize
        else:raise ValueError('unexpected nested array')
        if off>self.data.size:raise ValueError('truncated GGUF')
        return off-orig_offs,[],[],[typ.ARRAY,typ(kind)]
stats={}
def decode(tensor,raw,shape,device):
    kind=tensor.tensor_type.name
    if kind not in ('Q4_K','Q5_K','Q6_K') or len(shape)!=2 or torch.device(device).type!='cpu':
        return ref(tensor,raw,shape,device)
    t=time.perf_counter()
    if raw.dtype!=np.uint8 or not raw.flags.c_contiguous:raise ValueError('not contiguous uint8')
    out=torch.empty(shape,dtype=torch.bfloat16,device='cpu')
    if unpack(int(kind[1]),raw.ctypes.data,raw.nbytes,out.data_ptr(),out.numel(),8):raise ValueError(tensor.name)
    stats[kind]=stats.get(kind,0)+raw.nbytes
    stats['unpack_s']=stats.get('unpack_s',0)+time.perf_counter()-t
    return out
def main(prompt):
    old=gguf.GGUFReader
    with contextlib.redirect_stdout(sys.stderr):
        gguf.GGUFReader=Header
        q._decode=decode
        try:
            f,meta=condition.encode(prompt,lambda:None)
        finally:
            gguf.GGUFReader=old
            q._decode=ref
        stats['peak_ws']=psutil.Process().memory_info().peak_wset
        meta['fast_decode']=stats
    sys.stdout.buffer.write(json.dumps(meta).encode('ascii')+b'\n'+f.numpy().tobytes())
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    if sys.argv[1:]!=['--prompt-stdin']:raise ValueError('Expected stdin')
    main(sys.stdin.buffer.read().decode('utf8'))
