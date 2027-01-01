"""Bounded overlapped read queue for the unchanged MAGI MoE executor."""
from time import perf_counter as clock
import stripe,overlap
stripe.Readers=overlap.Readers

class RingLane(stripe.QueuedLane):
    def __init__(self,d,host,dev,src):
        super().__init__(d,host,dev,src)
        self.readers.shape=(4,8)
        self.stats.update(qd=4,mib=8)
    def enter(self,i):
        self.start=clock()
        super().enter(i)
    def routes(self,*args):
        self.gate_t=clock()
        for row in super().routes(*args):
            yield row
        self.end_t=clock()
    def finish(self):
        super().finish()
        if 2<=self.layer<=37:
            self.trace[-1].update(to_gate=self.gate_t-self.start,expert=self.end_t-self.gate_t,post=clock()-self.end_t)
    def close(self):
        self.pool.shutdown()
        self.io_total.update(self.readers.stats())
        super().close()
