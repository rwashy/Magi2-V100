"""Next-layer prefetch, with variable extension size for 5 s experiments.
Without deep probes. Uses the exact activity history only after its layer completed.
"""
from time import perf_counter as clock
from collections import defaultdict
import numpy as np
from quotas import layers,outer
from forecaster import demand_cost

def adjust_extension(n,limit,slack,stall):
    # Avoid trading a long per-step barrier for timelier speculation.
    if limit<=320:return 320
    assert n%32==limit%32==0 and 320<=n<=limit
    if slack>.040:return min(limit,n+32*min(4,max(1,int(slack/.040))))
    if slack<-.092 and stall>.024:return max(320,n-32*min(4,max(1,int(-slack/.050))))
    return n

def fit_extension(n,cap,sec,slack,stall):
    # A page here is the compressed expert on EACH device. Leave ~15 ms
    # of tail behind submit, within the normal router + plan interval.
    # Suppress one-step oscillations on the shared NVMe queue.
    lo=128 if sec==3 else 288
    assert lo<=n<=cap and n%32==cap%32==0
    correction=slack+.015
    if correction>.025:
        return min(cap,n+32*min(3,max(1,round(correction/.035))))
    if correction<-.024 and stall>.005:
        return max(lo,n-32*min(3,max(1,round(-correction/.035))))
    return n

def adjust(n,slack,stall):
    # Estimate one *pair* of pages per 1.05 ms in the common NVMe queue.
    # Include a short dispatch allowance. Hysteresis prevents repeated reversals.
    assert n in (128,160,192,224)
    if slack>.020:
        return min(224,n+32*(1+int(slack>.058)))
    if stall>.015 and slack<-.070:return max(128,n-32)
    return n

class Cadence:
    @property
    def wide(self):return self.current_width
    @wide.setter
    def wide(self,n):self.current_width=getattr(self,'next_width',n)
    def init_adaptation(self):
        super().init_adaptation()
        self.lengths={i:192 if i in outer and i!=2 else 224 for i in layers}
        self.extent={i:(self.recipe['extra'] if i==2 and self.recipe.get('fit') else
                        min(self.recipe.get('initial',576),self.recipe['extra'])) for i in layers}
        self.last_io=0
        self.last_lane=0
        self.load_hint={}
        self.prefix_values={}
        self.lifetime={}
        self.preference=self.value
        self.latest={}
    def value(self,key,n):
        i=key//4096
        a=key%2048
        return float(self.prefix_values[i][a+n]-self.prefix_values[i][a])
    def change(self):
        start=clock()
        last=self.log.joins[-36:]
        assert len(last)==36 and all(z['step']==self.rounds for z in last)
        ends=defaultdict(int)
        # On lane 1 the peer might already have started the next step.
        # Never include a new completion in the previous step's statistics.
        cutoff=last[-1]['drained']
        while self.last_io<len(self.log.read):
            a,b,d,i,kind,calls,total,size=self.log.read[self.last_io]
            if b>cutoff:break
            if kind==2:ends[i]=max(ends[i],b)
            self.last_io+=1
        stalled=defaultdict(float)
        for z in self.log.layers[self.last_lane:]:
            stalled[z['layer']]=max(stalled[z['layer']],sum((b-a)/1e6 for a,b,k in z['host'] if k==2))
        self.last_lane=len(self.log.layers)
        for z in last:
            i=z['layer']
            old=self.lengths[i]
            assert ends[i]>0 and ends[i]<=z['drained']
            slack=(z['submit']-ends[i])*1.e-6
            if self.recipe.get('fit'):
                self.extent[i]=fit_extension(self.extent[i],self.recipe['extra'],
                                              self.recipe['seconds'],slack,stalled[i])
            else:
                if i in outer and i!=2:
                    self.lengths[i]=adjust(old,slack,stalled[i])
                self.extent[i]=adjust_extension(self.extent[i],self.recipe['extra'],slack,stalled[i])
            self.latest[i].update(slack_s=slack,stall_s=stalled[i],next_prefix=self.lengths[i],next_ext=self.extent[i])
        self.stats['prefix_control_s']+=clock()-start
    def enter(self,i):
        if i==0 and self.rounds:self.change()
        super().enter(i)
        if i==0:self.kick(2)
    def kick(self,i):
        if self.running or i not in layers:return
        t=clock()
        self.next_width=self.lengths[i]
        self.carry_pages=self.extent[i]
        # Cold start gets a contiguous speculative extension. Afterward,
        # active history is culled using current resident membership in Carry.
        if not self.history.get(i):
            base=i*4096+self.d*2048
            self.history[i]=list(range(base+self.next_width,base+2048))
        super().kick(i)
        assert self.wide==self.next_width<=224 and self.running and 0<len(self.carry_next)<=self.carry_pages
        if self.carry_pages==320:assert len(self.carry_next)==320
        self.stats['forecast_order_s']+=clock()-t
    def plan(self,rows,H,E):
        t=clock()
        i=self.layer
        v=np.asarray([r[-1] for r in rows],dtype=np.float32).ravel()
        active=(v>0).astype(np.float32)
        self.load_hint[i]=float(demand_cost(v).sum())
        # Two feedback terms rank only useful *resident* run replacements.
        age=self.lifetime[i]=.80*active+.20*self.lifetime.get(i,active)
        score=.85*age+.15*np.tanh(v/450.)
        self.prefix_values[i]=np.cumsum(np.r_[0.,score],dtype=np.float64)
        ids=[k%2048 for k in self.carry_next]
        note=dict(step=self.rounds,lane=self.d,layer=i,prefix=self.wide,prefix_used=int(active[:self.wide].sum()),
                extension=len(ids),used=int(active[ids].sum()),active=int(active.sum()),cost=self.load_hint[i])
        self.latest[i]=note
        self.owner.cadence.append(note)
        self.stats['forecast_feedback_s']+=clock()-t
        yield from super().plan(rows,H,E)
    def close(self):
        self.preference=None
        super().close()
