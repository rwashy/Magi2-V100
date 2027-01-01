"""Balance routed work and I/O without changing gate choices, ownership, or reduction order."""
from broker import Broker
from time import perf_counter
class WorkBroker(Broker):
    def __init__(self,*a,**kw):
        self.service=[None,None]
        super().__init__(*a,**kw)
    def publish(self,d,gen,work,rate,late):
        # Only immutable numbers cross the reader lock. No wait for the peer.
        with self.cv:self.service[d]=(gen,work*rate,late)
    def pick(self):
        q=self.queues
        if all(q) and all(self.service) and all(self.load):
            a,b=self.service
            if (self.generation[0]==self.generation[1]==a[0]==b[0] and
                not q[0][0][2].early and not q[1][0][2].early and
                perf_counter()-min(q[0][0][1],q[1][0][1])<.04):
                if self.blocked[0]!=self.blocked[1]:
                    self.stats['p0_waiting']+=1
                    return int(self.blocked[1])
                progress=[(.7*self.sent[j]+.3*self.complete[j])/self.load[j] for j in (0,1)]
                # Bounded priority advance only during a close race. Original queue
                # fairness, aging and early requests stay in the parent broker.
                if abs(progress[0]-progress[1])<=.04 and abs(self.inflight[0]-self.inflight[1])<=1:
                    bias=(a[1]-b[1])/max(a[1]+b[1],1)+.022*(a[2]-b[2])
                    bias=max(-.035,min(.035,bias))
                    if abs(bias)>.006:
                        self.stats['p0_weighted']+=1
                        return int(progress[0]-progress[1]>bias)
        return super().pick()

def weigh(tile):
    # Account for routed tokens (the two GEMMs), packing and transfer. Constant
    # terms in token-equivalents are a scheduling heuristic, not GPU counters.
    return sum(hi-lo for _,_,lo,hi,_ in tile.spans)+384*len(tile.keys)+256*tile.origin.count(-1)
