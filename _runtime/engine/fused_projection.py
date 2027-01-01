"""Batched host dispatch only. Keep identical dimensions and FP16 projection math."""
import ctypes as ct
from pathlib import Path
import torch
P,I=ct.c_void_p,ct.c_int
dispatch=ct.CDLL(str(Path(__file__).resolve().parents[1]/'gemm'/'launch.dll')).project
dispatch.argtypes=[P,P,P,P,P,I,I,I,I,ct.POINTER(I),I,I]
dispatch.restype=I

class Projections:
    def __init__(self,e,algo=0):
        self.e=e
        self.fallback=e.grouped
        self.algo=algo

    def __call__(self,ops,raw,rows,counts,stats,force_loop=False):
        e=self.e
        n=len(rows)
        k=len(counts)
        pad=(max(counts)+7)//8*8
        if ((not force_loop and pad<=2048 and pad*k<=1.6*n)
          or not rows.is_contiguous() or n>5200 or not 1<=k<=8):
            return self.fallback(ops,raw,rows,counts,stats,force_loop)
        assert rows.is_cuda and rows.device==raw.device==torch.device('cuda',torch.cuda.current_device())
        assert rows.shape==(n,512) and rows.dtype==torch.float16
        assert len(raw)==k and min(counts)>0 and n==sum(counts)
        stats['loop_groups']+=1
        return self.ragged(ops,raw,rows,counts,stats)

    def ragged(self,ops,raw,rows,counts,stats,target=None):
        e=self.e
        n=len(rows);k=len(raw)
        assert 0<n==sum(counts) and min(counts)>=0 and len(counts) in (k,2*k) and len(counts)<=64
        assert rows.is_contiguous() and rows.shape==(n,512) and rows.dtype==torch.float16
        assert rows.is_cuda and rows.device==raw.device==torch.device('cuda',torch.cuda.current_device())
        gate,down=e.layout(raw)
        g=ops.unpack(e.FMT,gate)
        d=ops.unpack(e.FMT,down)
        assert g.shape==(k,4096,512) and d.shape==(k,512,2048)
        assert g.is_contiguous() and d.is_contiguous() and g.dtype==d.dtype==rows.dtype
        stream=torch.cuda.current_stream().cuda_stream
        handle=torch.cuda.current_blas_handle()
        lens=(I*len(counts))(*counts)
        def gemm(x,w,out=None):
            if out is None:out=x.new_empty((n,w.size(1)))
            else:assert out.shape==(n,w.size(1)) and out.is_contiguous() and out.dtype==x.dtype and out.device==x.device
            rc=dispatch(handle,stream,x.data_ptr(),w.data_ptr(),out.data_ptr(),n,w.size(1),w.size(2),len(counts),lens,self.algo,k)
            if rc:raise RuntimeError('cuBLAS dispatch failure '+str(rc))
            return out
        # Rotation works on each token independently. Concatenation does not
        # combine the GEMMs or change any part of the top-k reduction.
        mid=ops.rotate(gemm(rows,g),True)
        stats['native_dispatch']+=1
        stats['rotations_saved']+=sum((n+2047)//2048 for n in counts)-1
        return gemm(mid,d,target)
