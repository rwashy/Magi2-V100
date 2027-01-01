from geometry import B,K
"""Resolve the real SM70 paths without first queuing a two-second attention kernel.
One short tile run on constant tensors, outside of model inference and before CPU prompt join.
"""
import time
from integration import torch,select, V,N,D,SCALE
def prime(op):
    @torch.inference_mode()
    def one(d):
        import time
        t=time.perf_counter()
        q=torch.zeros((N,32 if d else 64,128),device=d,dtype=torch.float16)[:,:16]
        k=torch.zeros((N,4 if d else 8,128),device=d,dtype=torch.float16)[:,:2]
        v=torch.ones_like(k)
        sinks=torch.zeros((16,),device=d,dtype=torch.float32)
        if op.recipe:
            from dynamic import select_dynamic
            ids,heads,risk,aux=select_dynamic(q,k,2,op.recipe,1,op.cut,[])
        else:ids,heads,risk,aux=select(q,k,12 if op.mode.startswith('early') else 2,op.mode)
        # Cheap launch, 1/B of the video KV range plus the unchanged special rows.
        # This tensor is only used to load the kernels and is never exposed to the model.
        ids[:,:B,0]=K-2
        ku,vu=[z.transpose(0,1).contiguous() for z in (k,v)]
        raw=torch.empty((N,16,D),device=d,dtype=torch.float16)
        lse=torch.empty((16,N),device=d,dtype=torch.float32)
        rc=op.call(*[x.data_ptr() for x in (q,ku,vu,raw,lse)],N,q.stride(0),0,ids.data_ptr(),SCALE,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(('short launch',rc))
        detail=op.comp.apply(op.ops,q,k,v,raw,lse,sinks,q,aux)
        torch.cuda.synchronize(d)
        assert torch.isfinite(q[::100]).all() and q[100,3,1].item()>.99
        return dict(gpu=op.mapping[d],s=time.perf_counter()-t,host=detail)
    t=time.perf_counter()
    rows=[]
    for d in [1,0]:
        with torch.cuda.device(d):rows.append(one(d))
    torch.cuda.empty_cache()
    op.warmup=dict(seconds=time.perf_counter()-t,devices=rows)
    return op.warmup
