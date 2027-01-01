"""One child, one opt-in BM128 kernel. Preserve selector layout, GQA ratio and output strides."""
from pathlib import Path
import ctypes as c,hashlib,json
from geometry import N,COLS,ROWS,B
root=Path(__file__).resolve().parent
def enable(balance,variant,trace,policy=None):
    if variant is None:return
    assert 0<=variant<8 and B>0 and COLS==(N+63)//64 and ROWS==(N+127)//128 and ROWS<=2048
    if (variant,policy)!=(4,28):raise ValueError("Unsupported GQA configuration")
    import torch
    dll=root/'build/order.dll'
    digest=hashlib.sha256(dll.read_bytes()).hexdigest()
    fn=c.CDLL(str(dll)).forward
    fn.argtypes=list(balance.att.argtypes)+[c.c_int]+([c.c_void_p] if policy is not None else [])
    fn.restype=c.c_int
    data=trace.other['gqa_kernel']=dict(variant=variant,sha256=digest,calls=0)
    if policy is not None:data['kv_policy']=policy
    def invoke(*args):
        data['calls']+=1
        if policy is not None:
            # Same stream as the plan and consumer. Reuse by the allocator
            # stays ordered, including simultaneous calls on the other GPU.
            assert args[-1]==torch.cuda.current_stream().cuda_stream
            jobs=torch.empty(16*((args[5]+127)//128),device='cuda',dtype=torch.int32)
            return fn(*args,policy,jobs.data_ptr())
        return fn(*args,variant)
    balance.att=invoke
