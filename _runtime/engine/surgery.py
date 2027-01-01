"""Experimental video-only selection before expert grouping. Always use the real 256-way router."""
import torch
from geometry import VIDEO
from trim import Kernel
class Surgery:
    def __init__(self,plan):
        self.plan=plan
        self.ops=Kernel()
        self.stub=[torch.ones(256,device='cuda:'+str(d),dtype=torch.int32) for d in range(torch.cuda.device_count())]
        assert VIDEO*5.17*2048 < 2**31
    def variant(self,lane):
        return self.plan['variants'][lane.rounds-1]
    def enabled(self,lane):
        return self.variant(lane)!='R'
    def apply(self,lane,h,ids,prob,votes=None):
        if not self.enabled(lane):return
        assert ids.dtype==torch.int64 and prob.dtype==torch.float32 and ids.is_contiguous() and prob.is_contiguous()
        assert ids.shape==prob.shape and ids.shape[1]==8
        name=self.variant(lane)
        allowed=self.stub[lane.d]
        mode={'A':1,'B':1,'P':2,'H':3}[name]
        if mode&2:
            # Integer voting prevents non-associative FP32 atomics from deciding near ties.
            if votes is None:
                tally=torch.zeros_like(allowed)
                tally.scatter_add_(0,ids[:VIDEO].flatten(),(prob[:VIDEO].flatten()*2048).round().int())
                mandatory=torch.zeros_like(allowed)
                mandatory.scatter_(0,ids[VIDEO:].flatten(),1)
            else:
                assert name=='H'
                tally,mandatory=votes
            score=tally*(1-mandatory)
            value,index=score.sort(stable=True)
            # Tail mass per head is bounded. The selected pool changes with content.
            tol=.005 if lane.layer>=26 or lane.layer<=5 else .01
            limit=int(tol*VIDEO*5.16*2048)
            allowed=mandatory.scatter(0,index,(value.cumsum(0)>limit).int()) | mandatory
        tolerance=1000 if name=='A' else 1500
        self.ops.launch('trim',VIDEO,ids,prob,allowed,VIDEO,mode,tolerance,0)
