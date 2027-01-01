"""One long-lived set of read-only handles per worker, exact original FP32 router."""
from time import perf_counter as clock
import torch
from pace import Cadence
from moving import Moving
from interleave import build

def connect(e,trace,p):
    import queue2, interleave
    assert hasattr(queue2,'recipe')
    queue2.recipe=p.copy()
    if p['direct']:
        from dma import DMA
        interleave.Pipeline=DMA
    fields=None
    if p.get('unpack'):
        from planes import Fields
        fields=Fields()
    Target,call,owner=build(e,trace,'shared',workers=p['workers'],qd=p['depth'],mib=p['mib'],
                             advance=p['lead'],banks=p['banks'],merge=True,balance=True)
    if fields:
        close=owner.close
        def cleanup():
            close()
            fields.close()
        owner.close=cleanup
    class Ready(Cadence,Moving,Target):
        def monitor(self,log):
            super().monitor(log)
            self.fields=fields
            if p.get('async_check'):
                from background import Background
                self.probe=Background(self,log)
            if p['packed']:
                from staging import Readers, Assemble
                cold=self.early.inner.owner
                assert not cold.states and self.readers.inner.inner.direct.owner is cold
                handler=Readers(cold.source,*cold.shape,nt=p['nt'])
                self.early.inner.owner=handler
                if p['direct']:
                    from dma import Redirect
                    self.early.inner=Redirect(handler,self)
                    self.stage_gate=None
                    assert self.staged.data_ptr()==self.carry_ptr and self.carry_pages==p['extra']
                old=self.readers.inner
                self.readers.inner=Assemble(self,handler,p['nt'])
                old.close()
                self.stats['native_hot']=1
            log.other.update(params=p)
        def close(self):
            try:super().close()
            finally:
                if p.get('async_check') and hasattr(getattr(self,'probe',None),'verify_pool'):
                    self.probe.close()
    def with_branch(ops,lane,*args):
        # Called after the main stream drain and the lane clock anchors.
        if not p.get('tail') and lane.d==0 and getattr(trace,'branch',None) is not None:
            trace.branch.launch(lane.probe)
        return call(ops,lane,*args)
    return Ready,with_branch if p.get('fork') else call,owner
